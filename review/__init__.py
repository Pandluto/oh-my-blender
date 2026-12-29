"""Reference-versus-prototype visual inspection and measurement gate."""
from .gate import ReviewFailed
from .config import DEFAULTS, load_config
from ._cv import ReviewDependencyError
from .track import track  # Backend imports are deferred until measurement.
try:
    from .keyframes import keyframes
    from .inspection import breakdown, check_viewed, mark_viewed
    from .assets import asset_check
    from .subjects import inspect_subjects
    from ._track_predict import export_keyframes
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    # A bare interpreter can still launch the CLI and discover the review venv.

__all__ = ["ReviewFailed", "asset_check", "breakdown", "check_viewed", "export_keyframes", "inspect_subjects", "mark_viewed", "review", "track", "keyframes", "load_config", "register_measure", "DEFAULTS", "ReviewDependencyError"]


def __getattr__(name):
    # The module launcher must be able to discover a venv before numpy is available.
    if name in ("review", "register_measure"):
        from ._runner import review, register_measure
        globals().update(review=review, register_measure=register_measure)
        return globals()[name]
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
