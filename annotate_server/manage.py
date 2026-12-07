#!/usr/bin/env python3
"""Run offline annotation maintenance from one entry point."""
import argparse
import importlib
import sys


COMMANDS = {
    'review': 'make_result_review',
    'build-failures': 'tools.build_failure_data',
    'validate-failures': 'tools.validate_failure_data',
    'export-raptor-failures': 'tools.export_raptor_failures',
    'import-first-turn': 'tools.import_first_turn_annotations',
    'merge-conversations': 'tools.merge_conversation_data',
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    module = importlib.import_module(COMMANDS[args.command])
    previous = sys.argv
    try:
        sys.argv = [f'{parser.prog} {args.command}', *args.arguments]
        module.main()
    finally:
        sys.argv = previous


if __name__ == '__main__':
    main()
