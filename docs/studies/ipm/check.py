"""Run the IPM examples and the independent synthetic scene checks."""
from pathlib import Path
import sys
import unittest


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    suite = unittest.defaultTestLoader.discover(str(here / "tests"))
    if not suite.countTestCases():
        raise SystemExit("No scene tests found")
    suite.addTests(unittest.defaultTestLoader.loadTestsFromName("test_rules"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
