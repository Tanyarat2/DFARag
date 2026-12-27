"""Run annotation checks, optionally including headless browser integration."""
import argparse
from pathlib import Path
import unittest


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true",
                        help="Also launch installed headless browsers")
    args = parser.parse_args()
    tests = list(flatten(unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parent), pattern="test_*.py")))
    if not args.browser:
        selected = [test for test in tests if "browser" not in test.id().lower()]
        print(f"Browser integration excluded: {len(tests) - len(selected)} checks. "
              "Use --browser to include them.", flush=True)
        tests = selected
    result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(tests))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
