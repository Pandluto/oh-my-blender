"""Small, independent scene calibration and surface-transfer extension for IPM."""
from .matching import Match, match_patch
from .views import Camera, Fit, fit_views
from .surfaces import Pass, Baked, bake_points, color_drift
from .audit import Errors, check_holdout, reprojection_errors, summarize

__version__ = '1.0.0'
__all__ = ['Match', 'match_patch', 'Camera', 'Fit', 'fit_views', 'Pass', 'Baked', 'bake_points', 'color_drift',
           'Errors', 'check_holdout', 'reprojection_errors', 'summarize']
