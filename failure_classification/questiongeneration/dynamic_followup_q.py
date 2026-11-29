"""Compatibility entry point; B2 lives in Question_generation.B2."""
import sys

from Question_generation.B2 import dynamic_followup_q as _implementation


if __name__ == '__main__':
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
