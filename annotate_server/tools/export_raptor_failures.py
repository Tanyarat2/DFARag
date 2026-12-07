"""Compatibility command: export current RAG/Raptor failures, never historical runs."""
import sys

from tools.build_failure_data import main as build_main


def main():
    build_main(['--method', 'Raptor', *sys.argv[1:]])


if __name__ == '__main__':
    main()
