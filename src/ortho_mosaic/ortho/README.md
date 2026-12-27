# ortho

## Overview

True orthomosaics: photographs projected onto a surface model, each cell from a view with a clear line of sight, with seams where the views agree, even exposure, and blended seams.

## Components

| Component | Description |
|---|---|
| [true_ortho_generator.py](true_ortho_generator.py) | `TrueOrthoGenerator`: candidates, gains, labels, occlusion-checked cells and blending |
| [true_ortho.py](true_ortho.py) | `TrueOrtho`: the image, the view of every cell and the gains |
| [ortho_view.py](ortho_view.py) | `OrthoView`: a photograph with its calibrated camera and its ground footprint |
| [ortho_surface.py](ortho_surface.py) | `OrthoSurface`: heights, slopes and lines of sight of the surface model |
| [surface_visibility_tester.py](surface_visibility_tester.py) | `SurfaceVisibilityTester`: exact lines of sight over a surface, by max-mipmap ray marching |
| [surface_interpolation.py](surface_interpolation.py) | `SurfaceInterpolation`: flat cell columns or bilinear patches |
| [data_term.py](data_term.py) | `DataTerm`: ground resolution, vertical angle or normal angle |
| [view_scorer.py](view_scorer.py) | `ViewScorer`: the score of a view at surface points by a data term |
| [ortho_candidates.py](ortho_candidates.py) | `OrthoCandidates`: the views that see every node, with scores and colors |
| [seam_cost.py](seam_cost.py) | `SeamCost`: the pairwise cost of a seam, from the color difference of the views |
| [view_labeler.py](view_labeler.py) | `ViewLabeler`: abstract choice of a view at every node |
| [view_labelers/](view_labelers/README.md) | Implementations of `ViewLabeler` |
| [view_selection.py](view_selection.py) | `ViewSelection`: the labeling method, which builds its default labeler |
| [exposure_compensator.py](exposure_compensator.py) | `ExposureCompensator`: abstract gains of the views |
| [exposure_compensators/](exposure_compensators/README.md) | Implementations of `ExposureCompensator` |
| [exposure_compensation.py](exposure_compensation.py) | `ExposureCompensation`: the compensation method, which builds its default compensator |
| [blender.py](blender.py) | `Blender`: abstract composition of the views across seams |
| [blenders/](blenders/README.md) | Implementations of `Blender` |
| [blending.py](blending.py) | `Blending`: the blending method, which builds its default blender |
| [view_layer.py](view_layer.py) | `ViewLayer`: one view's colors on a window of the grid |
| [image_sampler.py](image_sampler.py) | `ImageSampler`: bilinear interpolation of an image between pixel centers |
