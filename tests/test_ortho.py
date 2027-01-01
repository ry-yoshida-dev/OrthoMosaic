import numpy as np
import pytest
from array_type import Float32Array, Float64Array, Int64Array
from scipy.interpolate import RegularGridInterpolator

from ortho_mosaic import Device
from ortho_mosaic.ortho import (
    AlphaExpansionLabeler,
    BestViewLabeler,
    Blending,
    DataTerm,
    ExposureCompensation,
    FeatherBlender,
    GainCompensator,
    IdentityExposureCompensator,
    MultibandBlender,
    OrthoCandidates,
    OrthoSurface,
    OrthoView,
    SeamCost,
    SharpBlender,
    SurfaceInterpolation,
    SurfaceVisibilityTester,
    TrueOrtho,
    TrueOrthoGenerator,
    ViewLayer,
    ViewScorer,
    ViewSelection,
)
from ortho_mosaic.raster import Raster, RasterGrid

from .aerial import (
    AERIAL_GRID,
    PinholeView,
    aerial_block,
    aerial_surface,
    trace,
    true_colors,
)

GAINS = [1.0, 0.85, 1.1, 0.95, 1.0, 1.15, 0.9]


@pytest.fixture(scope="module")
def views() -> list[PinholeView]:
    return aerial_block()


@pytest.fixture(scope="module")
def ortho(views: list[PinholeView]) -> TrueOrtho:
    surface, _ = aerial_surface()
    return TrueOrthoGenerator(device=Device.CPU).generate(surface, views)


def rough_surface() -> Raster:
    rng = np.random.default_rng(0)
    grid = RasterGrid(100.0, 500.0, 0.5, 80, 60)
    heights = 10.0 + np.cumsum(np.cumsum(rng.normal(0.0, 0.3, grid.shape), 0), 1) * 0.05
    heights[20:30, 30:45] += 8.0
    return Raster(grid, heights, np.ones(grid.shape, np.bool_))


def sampled_clearance(
    surface: Raster,
    interpolation: SurfaceInterpolation,
    point: Float64Array,
    eye: Float64Array,
) -> float:
    """Return the most the surface rises above a segment, in cells, by dense sampling."""
    grid = surface.grid
    is_bilinear = interpolation == SurfaceInterpolation.BILINEAR
    surface_at = RegularGridInterpolator(
        (grid.row_centers()[::-1], grid.column_centers()),
        np.asarray(surface.values, dtype=np.float64)[::-1],
        method="linear" if is_bilinear else "nearest",
        bounds_error=False,
        fill_value=None,
    )
    if interpolation == SurfaceInterpolation.BILINEAR:
        lower = np.array([grid.column_centers()[0], grid.row_centers()[-1]])
        upper = np.array([grid.column_centers()[-1], grid.row_centers()[0]])
    else:
        lower, upper = grid.lower, grid.upper
    samples = point + np.linspace(0.0, 1.0, 20001)[1:, None] * (eye - point)
    is_inside = np.all(
        np.logical_and(samples[:, :2] >= lower, samples[:, :2] <= upper), axis=1
    )
    samples = samples[is_inside]
    if len(samples) == 0:
        return -np.inf
    rises = (surface_at(samples[:, [1, 0]]) - samples[:, 2]) / grid.cell_size
    return float(np.max(rises))


@pytest.mark.parametrize("interpolation", list(SurfaceInterpolation))
def test_surface_visibility_matches_dense_sampling(
    interpolation: SurfaceInterpolation,
) -> None:
    surface = rough_surface()
    tester = SurfaceVisibilityTester(surface, interpolation, device=Device.CPU)
    rng = np.random.default_rng(1)
    centers = surface.grid.cell_centers().reshape(-1, 2)
    points = np.concatenate(
        [centers, np.asarray(surface.values, dtype=np.float64).reshape(-1, 1)], 1
    )
    compared = 0
    for trial in range(4):
        eye = np.array(
            [rng.uniform(80, 160), rng.uniform(450, 540), rng.uniform(20, 60)]
        )
        is_visible = tester.is_visible(points, eye)
        for index in range(trial, len(points), 80):
            rise = sampled_clearance(
                surface, interpolation, points[index : index + 1].reshape(3), eye
            )
            # Dense sampling cannot settle rays that graze the clearance.
            if abs(rise - tester.clearance) < 0.003:
                continue
            compared += 1
            assert is_visible[index] == (rise <= tester.clearance)
    assert compared > 200


def test_surface_visibility_shadow_of_a_wall() -> None:
    grid = RasterGrid(0.0, 10.0, 1.0, 10, 10)
    heights = np.zeros(grid.shape)
    heights[:, 5] = 4.0
    surface = Raster(grid, heights, np.ones(grid.shape, np.bool_))
    tester = SurfaceVisibilityTester(surface, device=Device.CPU)
    centers = grid.cell_centers().reshape(-1, 2)
    points = np.concatenate([centers, heights.reshape(-1, 1)], axis=1)
    # An eye high to the east: the wall's columns span x in [5, 6] and rise to 4.
    eye = np.array([20.0, 5.0, 60.0])
    is_visible = tester.is_visible(points, eye).reshape(grid.shape)
    x = centers[:, 0].reshape(grid.shape)
    # The ray from x reaches height 4 at x + 4 (20 - x) / 60, clear if before x = 5.
    expected = np.logical_or(x > 5.0, x + 4.0 * (20.0 - x) / 60.0 < 5.0)
    assert not np.all(expected)
    np.testing.assert_array_equal(is_visible, expected)
    # Straight above, every point is visible.
    assert np.all(tester.is_visible(points[[2, 3]], np.array([2.5, 9.5, 50.0])))


@pytest.mark.parametrize("interpolation", list(SurfaceInterpolation))
def test_surface_visibility_border_cells_of_a_georeferenced_grid(
    interpolation: SurfaceInterpolation,
) -> None:
    # Far from the origin, border cell centers round just beyond the patches.
    grid = RasterGrid(500000.0, 4000000.0, 0.05, 300, 300)
    rng = np.random.default_rng(5)
    heights = 30.0 + rng.normal(0.0, 0.01, grid.shape)
    for _ in range(40):
        corner = rng.integers(0, 280, 2)
        row, column = corner.item(0), corner.item(1)
        heights[row : row + 20, column : column + 20] += rng.uniform(1.0, 3.0)
    surface = Raster(grid, heights, np.ones(grid.shape, np.bool_))
    tester = SurfaceVisibilityTester(surface, interpolation, device=Device.CPU)
    eye = np.array([500007.5, 3999992.5, 31.0])
    border = np.concatenate([np.arange(300) + 299 * 300, np.arange(300) * 300])
    rows, columns = np.divmod(border, 300)
    points = np.stack(
        [
            grid.origin_x + (columns + 0.5) * grid.cell_size,
            grid.origin_y - (rows + 0.5) * grid.cell_size,
            heights[rows, columns],
        ],
        axis=1,
    )
    is_visible = tester.is_visible(points, eye)
    compared = 0
    for index in range(0, len(points), 3):
        rise = sampled_clearance(
            surface, interpolation, points[index : index + 1].reshape(3), eye
        )
        if abs(rise - tester.clearance) < 0.01:
            continue
        compared += 1
        assert is_visible[index] == (rise <= tester.clearance)
    assert compared > 100
    # One eye per point gives the same answers.
    eyes = np.tile(eye, (len(points), 1))
    np.testing.assert_array_equal(tester.is_visible(points, eyes), is_visible)


def test_surface_visibility_validation() -> None:
    grid = RasterGrid(0.0, 2.0, 1.0, 2, 2)
    with pytest.raises(ValueError, match="single band"):
        _ = SurfaceVisibilityTester(
            Raster(grid, np.zeros((2, 2, 3)), np.ones((2, 2), np.bool_))
        )
    with pytest.raises(ValueError, match="finite heights"):
        _ = SurfaceVisibilityTester(
            Raster(grid, np.zeros((2, 2)), np.zeros((2, 2), np.bool_))
        )
    surface = Raster(grid, np.zeros((2, 2)), np.ones((2, 2), np.bool_))
    with pytest.raises(ValueError, match="clearance"):
        _ = SurfaceVisibilityTester(surface, clearance=-1.0)
    tester = SurfaceVisibilityTester(surface, device=Device.CPU)
    with pytest.raises(ValueError, match="shape"):
        _ = tester.is_visible(np.zeros((3, 2)), np.zeros(3))
    with pytest.raises(ValueError, match="eyes"):
        _ = tester.is_visible(np.zeros((3, 3)), np.zeros((2, 3)))


def test_true_ortho_matches_the_scene(ortho: TrueOrtho) -> None:
    _, is_edge = aerial_surface()
    errors = np.mean(np.abs(np.asarray(ortho.image.values) - true_colors()), axis=2)
    is_valid = ortho.image.is_valid
    assert np.mean(is_valid) > 0.99
    np.testing.assert_array_equal(is_valid, ortho.labels >= 0)
    is_scored = np.logical_and(is_valid, ~is_edge)
    assert np.median(errors[is_scored]) < 0.003
    assert np.percentile(errors[is_scored], 99) < 0.01
    # Only pixels straddling a box edge in a photograph mix wall and ground.
    assert np.sum(errors[is_scored] > 0.15) <= 5
    assert np.all(np.equal(np.asarray(ortho.image.values)[~is_valid], 0.0))


def test_every_cell_shows_a_view_that_sees_it(
    ortho: TrueOrtho, views: list[PinholeView]
) -> None:
    surface, is_edge = aerial_surface()
    centers = AERIAL_GRID.cell_centers()
    heights = np.asarray(surface.values)
    blocked = 0
    scored = 0
    for index, view in enumerate(views):
        rows, columns = np.nonzero(
            np.logical_and(np.equal(ortho.labels, index), ~is_edge)
        )
        points = np.concatenate(
            [centers[rows, columns], heights[rows, columns][:, None]], axis=1
        )
        origins = np.tile(view.camera_center, (len(points), 1))
        hits, _ = trace(origins, points - origins)
        blocked += int(np.sum(np.linalg.norm(hits - points, axis=1) > 0.05))
        scored += len(points)
    assert scored > 0.9 * AERIAL_GRID.cell_count
    assert blocked <= 0.001 * scored


def test_gain_compensation_evens_out_exposures() -> None:
    surface, is_edge = aerial_surface()
    views = aerial_block(GAINS)
    results = {
        compensation: TrueOrthoGenerator(
            compensator=compensation.build(), device=Device.CPU
        ).generate(surface, views)
        for compensation in ExposureCompensation
    }
    np.testing.assert_array_equal(results[ExposureCompensation.NONE].gains, 1.0)
    gains = results[ExposureCompensation.GAIN].gains
    # The compensated exposures spread far less than the photographed ones.
    exposures = np.asarray(GAINS)[:, None] * gains
    assert np.std(exposures) < 0.4 * np.std(GAINS)
    errors = {
        compensation: np.median(
            np.mean(np.abs(np.asarray(result.image.values) - true_colors()), axis=2)[
                np.logical_and(result.image.is_valid, ~is_edge)
            ]
        )
        for compensation, result in results.items()
    }
    assert errors[ExposureCompensation.GAIN] < 0.5 * errors[ExposureCompensation.NONE]


def test_gain_compensator_recovers_a_ratio() -> None:
    rng = np.random.default_rng(2)
    nodes = np.arange(500)
    colors = rng.uniform(0.2, 0.8, (500, 3)).astype(np.float32)
    candidates = OrthoCandidates(
        np.concatenate([nodes, nodes]),
        np.repeat([0, 1], 500),
        np.ones(1000),
        np.concatenate([colors, 0.8 * colors]),
        500,
        2,
    )
    gains = GainCompensator(gain_deviation=100.0).gains(candidates)
    np.testing.assert_allclose(gains[1, :] / gains[0, :], 1.25, rtol=1e-3)
    # The default prior keeps the gains nearer one, as in the paper.
    shrunk = GainCompensator().gains(candidates)
    ratios = shrunk[1, :] / shrunk[0, :]
    assert 1.0 < ratios.item(np.argmin(ratios)) <= ratios.item(np.argmax(ratios)) < 1.25
    with pytest.raises(ValueError, match="deviations"):
        _ = GainCompensator(noise_deviation=0.0)


@pytest.mark.parametrize("data_term", list(DataTerm))
def test_data_terms(data_term: DataTerm, views: list[PinholeView]) -> None:
    surface, is_edge = aerial_surface()
    result = TrueOrthoGenerator(data_term=data_term, device=Device.CPU).generate(
        surface, views
    )
    errors = np.mean(np.abs(np.asarray(result.image.values) - true_colors()), axis=2)
    assert np.median(errors[np.logical_and(result.image.is_valid, ~is_edge)]) < 0.005


def test_nadir_view_wins_by_vertical_angle(views: list[PinholeView]) -> None:
    surface, _ = aerial_surface()
    result = TrueOrthoGenerator(
        data_term=DataTerm.VERTICAL_ANGLE,
        labeler=BestViewLabeler(),
        label_stride=1,
        device=Device.CPU,
    ).generate(surface, views)
    # The nadir camera is above the grid center and sees it.
    assert result.labels[80, 100] == 4


def test_alpha_expansion_places_fewer_seams() -> None:
    rng = np.random.default_rng(4)
    rows, columns, view_count = 30, 40, 3
    node_count = rows * columns
    nodes = np.tile(np.arange(node_count), view_count)
    views = np.repeat(np.arange(view_count), node_count)
    # Nearly equal scores and agreeing colors: the best view flips at random.
    scores = 1.0 + rng.uniform(0.0, 0.05, len(nodes))
    colors = np.tile(rng.uniform(0.0, 1.0, (node_count, 3)), (view_count, 1)).astype(
        np.float32
    )
    candidates = OrthoCandidates(nodes, views, scores, colors, node_count, view_count)

    def seams(labels: Int64Array) -> int:
        grid = labels.reshape(rows, columns)
        vertical = np.count_nonzero(np.not_equal(grid[1:], grid[:-1]))
        return int(vertical + np.count_nonzero(np.not_equal(grid[:, 1:], grid[:, :-1])))

    best = seams(BestViewLabeler().label(candidates, (rows, columns)))
    expanded = seams(AlphaExpansionLabeler().label(candidates, (rows, columns)))
    assert best > 1000
    assert expanded < 0.1 * best


def test_invalid_surface_cells_stay_invalid(views: list[PinholeView]) -> None:
    surface, _ = aerial_surface()
    is_valid = np.ones(AERIAL_GRID.shape, np.bool_)
    is_valid[50:70, 120:150] = False
    holed = Raster(AERIAL_GRID, surface.values, is_valid)
    result = TrueOrthoGenerator(device=Device.CPU).generate(holed, views)
    assert not np.any(result.image.is_valid[~is_valid])
    assert np.all(np.equal(result.labels[~is_valid], -1))


@pytest.mark.parametrize("blending", list(Blending))
def test_blenders_keep_agreeing_views(blending: Blending) -> None:
    rng = np.random.default_rng(3)
    height, width = 70, 90
    image = rng.uniform(0.0, 1.0, (height, width, 3)).astype(np.float32)
    labels = np.zeros((height, width), np.int64)
    labels[:, 40:] = 1
    labels[50:, :20] = 2
    labels[:3, :3] = -1
    blender = blending.build()
    layers: list[ViewLayer] = []
    for view in range(3):
        rows, columns = np.nonzero(np.equal(labels, view))
        margin, alignment = blender.margin, blender.alignment
        top = max(int(rows.min()) - margin, 0) // alignment * alignment
        left = max(int(columns.min()) - margin, 0) // alignment * alignment
        bottom = min(int(rows.max()) + margin + 1, height)
        right = min(int(columns.max()) + margin + 1, width)
        is_seen = rng.uniform(size=(bottom - top, right - left)) < 0.7
        is_own = np.equal(labels[top:bottom, left:right], view)
        is_seen = np.logical_or(is_seen, is_own)
        layers.append(
            ViewLayer(view, top, left, image[top:bottom, left:right], is_seen, is_own)
        )
    sharp = np.where((labels >= 0)[:, :, None], image, np.float32(0.0))
    result = blender.blend(labels, sharp, iter(layers))
    is_labeled = labels >= 0
    np.testing.assert_allclose(result[is_labeled], image[is_labeled], atol=2e-3)


def test_multiband_blending_hides_an_exposure_step() -> None:
    height, width = 64, 128
    labels = np.zeros((height, width), np.int64)
    labels[:, 64:] = 1
    flat = np.full((height, width, 3), 0.5, dtype=np.float32)
    seen = np.ones((height, width), np.bool_)
    is_left = np.equal(labels, 0)
    layers = [
        ViewLayer(0, 0, 0, flat, seen, is_left),
        ViewLayer(1, 0, 0, flat * 1.2, seen, ~is_left),
    ]
    sharp = np.where(is_left[:, :, None], flat, flat * 1.2)

    def largest_step(image: Float32Array) -> float:
        steps = np.abs(np.diff(image, axis=1))
        return steps.astype(np.float64).item(np.argmax(steps))

    steps = {
        type(blender).__name__: largest_step(blender.blend(labels, sharp, layers))
        for blender in (MultibandBlender(), FeatherBlender(), SharpBlender())
    }
    assert steps["SharpBlender"] == pytest.approx(0.1, abs=1e-6)
    assert steps["MultibandBlender"] < 0.02
    assert steps["FeatherBlender"] < 0.02


def test_candidates() -> None:
    candidates = OrthoCandidates(
        np.array([1, 0, 1, 2]),
        np.array([1, 0, 0, 1]),
        np.array([2.0, 1.0, 4.0, 3.0]),
        np.array([[0.1] * 3, [0.2] * 3, [0.3] * 3, [0.4] * 3], dtype=np.float32),
        4,
        2,
    )
    np.testing.assert_array_equal(candidates.views, [0, 0, 1, 1])
    np.testing.assert_array_equal(candidates.nodes, [0, 1, 1, 2])
    np.testing.assert_array_equal(candidates.best_views(), [0, 0, 1, -1])
    np.testing.assert_allclose(candidates.relative_costs(), [0.0, 0.0, 0.5, 0.0])
    entries, is_found = candidates.find(np.array([1, 2, 3, 0]), np.array([1, 0, 1, -1]))
    np.testing.assert_array_equal(is_found, [True, False, False, False])
    assert entries[0] == 2
    with pytest.raises(ValueError, match="once"):
        _ = OrthoCandidates(
            np.array([0, 0]),
            np.array([0, 0]),
            np.ones(2),
            np.zeros((2, 3), np.float32),
            1,
            1,
        )
    with pytest.raises(ValueError, match="positive"):
        _ = OrthoCandidates(
            np.array([0]),
            np.array([0]),
            np.zeros(1),
            np.zeros((1, 3), np.float32),
            1,
            1,
        )


def test_seam_cost() -> None:
    candidates = OrthoCandidates(
        np.array([0, 1, 0, 1]),
        np.array([0, 0, 1, 1]),
        np.ones(4),
        np.array([[0.0] * 3, [0.5] * 3, [0.2] * 3, [0.5] * 3], dtype=np.float32),
        3,
        2,
    )
    cost = SeamCost(candidates, np.array([0, 1]), np.array([1, 2]), 0.1, 2.0)
    edges = np.array([0, 0, 0, 1])
    first = np.array([0, 0, 1, 0])
    second = np.array([1, 0, -1, 1])
    # Edge 0: differences 0.2 at node 0 and 0 at node 1; edge 1: node 2 unseen.
    np.testing.assert_allclose(cost.costs(edges, first, second), [0.3, 0.0, 0.0, 0.1])


def test_enumerations_build_their_classes() -> None:
    assert isinstance(ViewSelection.ALPHA_EXPANSION.build(), AlphaExpansionLabeler)
    assert isinstance(ViewSelection.BEST_VIEW.build(), BestViewLabeler)
    assert isinstance(ExposureCompensation.GAIN.build(), GainCompensator)
    assert isinstance(ExposureCompensation.NONE.build(), IdentityExposureCompensator)
    assert isinstance(Blending.MULTIBAND.build(), MultibandBlender)
    assert isinstance(Blending.FEATHER.build(), FeatherBlender)
    assert isinstance(Blending.NONE.build(), SharpBlender)


def test_to_uint8(ortho: TrueOrtho) -> None:
    raster = ortho.to_uint8()
    values = np.asarray(raster.values)
    assert values.dtype == np.uint8
    expected = np.rint(np.asarray(ortho.image.values) * 255.0)
    np.testing.assert_array_equal(values, expected.astype(np.uint8))


def test_generator_validation() -> None:
    with pytest.raises(ValueError, match="label stride"):
        _ = TrueOrthoGenerator(label_stride=0)
    with pytest.raises(ValueError, match="chunk size"):
        _ = TrueOrthoGenerator(chunk_size=0)
    with pytest.raises(ValueError, match="weights"):
        _ = AlphaExpansionLabeler(smoothness=-1.0)


@pytest.mark.parametrize("label_stride", [1, 3, 4])
@pytest.mark.parametrize("data_term", list(DataTerm))
def test_every_visible_cell_has_a_view(
    views: list[PinholeView], label_stride: int, data_term: DataTerm
) -> None:
    surface, _ = aerial_surface()
    heights = np.asarray(surface.values, dtype=np.float64).copy()
    is_valid = np.ones(AERIAL_GRID.shape, np.bool_)
    # A hole in a roof, and cells beside it, seen from the side.
    is_valid[70:80, 55:65] = False
    surface = Raster(AERIAL_GRID, heights, is_valid)
    points = np.concatenate(
        [AERIAL_GRID.cell_centers().reshape(-1, 2), heights.reshape(-1, 1)], axis=1
    )
    view = views[5]
    _, is_seen = view.observe(points)
    tester = SurfaceVisibilityTester(surface, device=Device.CPU)
    is_seen &= tester.is_visible(points, view.camera_center)
    result = TrueOrthoGenerator(
        data_term=data_term, label_stride=label_stride, device=Device.CPU
    ).generate(surface, [view])
    np.testing.assert_array_equal(
        result.image.is_valid, is_seen.reshape(AERIAL_GRID.shape) & is_valid
    )


def test_slopes_keep_walls_and_holes_out() -> None:
    grid = RasterGrid(0.0, 0.0, 0.5, 8, 6)
    centers = grid.cell_centers()
    heights = 0.4 * centers[..., 0] - 0.2 * centers[..., 1]
    heights[:, 5:] += 10.0
    is_valid = np.ones(grid.shape, np.bool_)
    is_valid[2, 2] = False
    surface = OrthoSurface.from_raster(
        Raster(grid, np.where(is_valid, heights, 0.0), is_valid),
        SurfaceInterpolation.NEAREST,
        0.01,
        Device.CPU,
        1 << 20,
    )
    slopes = surface.slopes(np.flatnonzero(is_valid))
    np.testing.assert_allclose(slopes, np.tile([0.4, -0.2], (len(slopes), 1)))


def test_multiband_blending_of_one_view_is_lossless_over_scattered_cells(
    views: list[PinholeView],
) -> None:
    surface, _ = aerial_surface()
    is_valid = np.zeros(AERIAL_GRID.shape, np.bool_)
    is_valid[64, 64] = True
    is_valid[96:98, 64:66] = True
    is_valid[30:33, 20:180] = True
    is_valid[110:150, 90:130] = True
    holed = Raster(AERIAL_GRID, surface.values, is_valid)
    images = [
        np.asarray(
            TrueOrthoGenerator(blender=blender, device=Device.CPU)
            .generate(holed, [views[4]])
            .image.values
        )
        for blender in (MultibandBlender(), SharpBlender())
    ]
    np.testing.assert_allclose(images[0], images[1], atol=1e-5)


@pytest.mark.parametrize("selection", list(ViewSelection))
def test_views_that_see_nothing_leave_the_image_empty(
    views: list[PinholeView], selection: ViewSelection
) -> None:
    grid = RasterGrid(9000.0, 9000.0, 1.0, 20, 10)
    surface = Raster(grid, np.zeros(grid.shape), np.ones(grid.shape, np.bool_))
    result = TrueOrthoGenerator(labeler=selection.build(), device=Device.CPU).generate(
        surface, views
    )
    assert not np.any(result.image.is_valid)


@pytest.mark.parametrize("blending", list(Blending))
def test_blended_colors_stay_in_range(blending: Blending) -> None:
    labels = np.zeros((8, 9), np.int64)
    bright = np.full((8, 9, 3), 1.2, dtype=np.float32)
    seen = np.ones((8, 9), np.bool_)
    layers = [ViewLayer(0, 0, 0, bright, seen, seen)]
    result = blending.build().blend(labels, bright, layers)
    np.testing.assert_allclose(result, 1.0, atol=1e-6)


def test_visibility_does_not_depend_on_the_chunk_size() -> None:
    surface = rough_surface()
    centers = surface.grid.cell_centers().reshape(-1, 2)
    heights = np.asarray(surface.values, dtype=np.float64).reshape(-1, 1)
    points = np.concatenate([centers, heights], axis=1)[::37]
    eye = np.array([120.0, 500.0, 20.0])
    expected = SurfaceVisibilityTester(surface, device=Device.CPU).is_visible(
        points, eye
    )
    assert 0 < np.count_nonzero(expected) < len(points)
    single = SurfaceVisibilityTester(surface, device=Device.CPU, chunk_size=1)
    np.testing.assert_array_equal(single.is_visible(points, eye), expected)
    with pytest.raises(ValueError, match="chunk size"):
        _ = SurfaceVisibilityTester(surface, chunk_size=0)
    with pytest.raises(ValueError, match="finite coordinates"):
        _ = single.is_visible(np.full((1, 3), np.nan), eye)


def test_views_take_images_of_the_camera(views: list[PinholeView]) -> None:
    camera = views[0].camera
    shape = (views[0].height, views[0].width)
    gray = OrthoView(np.ones(shape), camera)
    assert not gray.image.flags.writeable
    for image in (
        np.zeros((*shape, 4), np.uint8),
        np.zeros((*shape, 1), np.uint8),
        np.zeros((shape[1], shape[0]), np.uint8),
        np.full(shape, 1.01),
        np.full(shape, -0.01),
        np.full(shape, np.nan),
        np.zeros(shape, np.uint16),
    ):
        with pytest.raises(ValueError, match="Invalid image"):
            _ = OrthoView(image, camera)


def candidates_of(nodes: list[int], views: list[int], score_count: int) -> None:
    _ = OrthoCandidates(
        np.array(nodes, dtype=np.int64),
        np.array(views, dtype=np.int64),
        np.ones(score_count),
        np.zeros((len(nodes), 3), np.float32),
        2,
        2,
    )


def test_candidates_stay_within_the_nodes_and_views() -> None:
    candidates_of([0, 1], [0, 1], 2)
    with pytest.raises(ValueError, match="one length"):
        candidates_of([0, 1], [0, 1], 1)
    for node in (-1, 2):
        with pytest.raises(ValueError, match="nodes in"):
            candidates_of([node], [0], 1)
        with pytest.raises(ValueError, match="views in"):
            candidates_of([0], [node], 1)
    nothing = np.zeros(0, np.int64)
    empty = OrthoCandidates(
        nothing, nothing, np.zeros(0), np.zeros((0, 3), np.float32), 2, 2
    )
    _, is_found = empty.find(np.array([0, 1]), np.array([0, 1]))
    np.testing.assert_array_equal(is_found, [False, False])


def test_layers_own_only_cells_they_see_inside_the_grid() -> None:
    colors = np.zeros((2, 3, 3), np.float32)
    is_seen = np.ones((2, 3), np.bool_)
    layer = ViewLayer(0, 4, 5, colors, is_seen, is_seen)
    assert layer.window == (slice(4, 6), slice(5, 8))
    with pytest.raises(ValueError, match="Invalid colors"):
        _ = ViewLayer(0, 0, 0, colors[..., :2], is_seen, is_seen)
    for seen, own in ((is_seen[:1], is_seen), (is_seen, is_seen[:, :2])):
        with pytest.raises(ValueError, match="Invalid masks"):
            _ = ViewLayer(0, 0, 0, colors, seen, own)
    with pytest.raises(ValueError, match="own cells must be seen"):
        _ = ViewLayer(0, 0, 0, colors, ~is_seen, is_seen)
    for top, left in ((-1, 0), (0, -1)):
        with pytest.raises(ValueError, match="Invalid window"):
            _ = ViewLayer(0, top, left, colors, is_seen, is_seen)


@pytest.mark.parametrize("data_term", [DataTerm.VERTICAL_ANGLE, DataTerm.NORMAL_ANGLE])
@pytest.mark.parametrize("distance", [0.1, 50.0])
def test_angle_scores_are_cosines_at_any_distance(
    data_term: DataTerm, distance: float, views: list[PinholeView]
) -> None:
    direction = np.array([[0.6, 0.0, -0.8]])
    points = views[0].camera_center[None, :] + distance * direction
    scores = ViewScorer(data_term).scores(
        views[0], points, np.array([[0.75, 0.0]]), np.zeros((1, 2)), 1.0
    )
    # The sight is (-0.6, 0, 0.8), and so is the normal of the slope 0.75.
    expected = 0.8 if data_term == DataTerm.VERTICAL_ANGLE else 1.0
    np.testing.assert_allclose(scores, [expected], rtol=1e-9)


def test_label_nodes_lie_in_the_middle_of_their_cells() -> None:
    grid = RasterGrid(0.0, 10.0, 1.0, 11, 9)
    surface = OrthoSurface.from_raster(
        Raster(grid, np.zeros(grid.shape), np.ones(grid.shape, np.bool_)),
        SurfaceInterpolation.NEAREST,
        0.01,
        Device.CPU,
        1 << 20,
    )
    rows, columns = surface.node_axes(4)
    np.testing.assert_array_equal(rows, [2, 6, 8])
    np.testing.assert_array_equal(columns, [2, 6, 10])


@pytest.mark.parametrize(
    "shift", [(1.9, 0.0), (-1.9, 0.0), (0.0, 1.9), (0.0, -1.9)], ids=str
)
def test_slopes_toward_the_next_cell_hide_points(shift: tuple[float, float]) -> None:
    grid = RasterGrid(0.0, 11.0, 1.0, 11, 11)
    heights = np.zeros(grid.shape)
    # A block around the flat middle, whose foot rises over one cell on every side.
    heights[:4, :] = heights[7:, :] = 4.0
    heights[:, :4] = heights[:, 7:] = 4.0
    surface = Raster(grid, heights, np.ones(grid.shape, np.bool_))
    tester = SurfaceVisibilityTester(
        surface, SurfaceInterpolation.BILINEAR, device=Device.CPU
    )
    point = np.array([[5.5, 5.5, 0.0]])
    # The surface rises to 3.6 under the eye, 0.1 before the top of the slope.
    eye = np.array([5.5 + shift[0], 5.5 + shift[1], 0.0])
    for height, is_visible in ((3.0, False), (5.0, True)):
        eye[2] = height
        assert tester.is_visible(point, eye).tolist() == [is_visible]
