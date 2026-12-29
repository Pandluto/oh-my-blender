"""Run the shard CLI from a checkout with any directory name."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    spec = spec_from_file_location("blender2dkits", root / "__init__.py")
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    from blender2dkits.review.shards.cli import main

    raise SystemExit(main())
