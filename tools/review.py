"""Launch the review CLI, including from a Python without numpy or cv2."""
import sys
from pathlib import Path
from runpy import run_path
from importlib.util import module_from_spec, spec_from_file_location

def load_checkout():
    root = Path(__file__).resolve().parents[1]
    if root.name == "blender2dkits":
        sys.path.insert(0, str(root.parent))
    # The checkout directory can have any name, including a git worktree name.
    spec = spec_from_file_location("blender2dkits", root / "__init__.py")
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)


if __name__ == "__main__":
    load_checkout()
    # Interpreter discovery must work before loading review's optional libraries.
    cli = Path(__file__).resolve().parents[1] / "review" / "cli.py"
    raise SystemExit(run_path(str(cli))["main"]())
