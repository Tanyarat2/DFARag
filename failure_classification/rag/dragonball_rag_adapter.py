"""Compatibility entry point for Question_generation.B2.dragonball_rag_adapter."""
import sys

from Question_generation.B2 import dragonball_rag_adapter as _implementation


if __name__ == '__main__':
    _implementation.check_runtime()
    print('Dragonball CUDA runtime available')
else:
    sys.modules[__name__] = _implementation
