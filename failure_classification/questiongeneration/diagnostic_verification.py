"""Compatibility import for Question_generation.B2.diagnostic_verification."""
import sys

from Question_generation.B2 import diagnostic_verification as _implementation


sys.modules[__name__] = _implementation
