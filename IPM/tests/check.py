"""Run every IPM test from a source checkout, including in isolated Python."""
from pathlib import Path
import sys
import unittest


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent.parent))
    suite = unittest.defaultTestLoader.discover(str(here))
    if not suite.countTestCases():
        raise SystemExit("No IPM tests found")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
