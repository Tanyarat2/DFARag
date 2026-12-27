"""Launch the data, judge, annotation and classification tools from one place."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "annotate": ("annotate_server/annotation_server.py",),
    "prepare": ("judge_run/prepare_input.py",),
    "judge": ("judge_run/judge_mtrag.py",),
    "export-failures": ("annotate_server/manage.py", "build-failures"),
    "validate-failures": ("annotate_server/manage.py", "validate-failures"),
    "classify": ("-m", "failure_classification.experiments.run_document_threshold_pilot"),
    "viewer": ("-m", "failure_classification.experiments.build_document_threshold_viewer"),
    "questions-static": ("-m", "failure_classification.questiongeneration.xie_method"),
    "questions-dynamic": ("-m", "failure_classification.questiongeneration.dynamic_followup_q"),
}


def doctor():
    """Check prerequisites without inference or modifying datasets."""
    ok = sys.version_info >= (3, 10)
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    print(f"Project {ROOT}")
    for module in ("yaml", "dotenv", "openai", "pydantic"):
        found = importlib.util.find_spec(module) is not None
        ok = ok and found
        print(f"{module}: {'available' if found else 'missing'}")
    for relative in ("judge_run/runs/Vector/input.json",
                     "dataset/singleturn/annotations_with_passages_final_answer.jsonl"):
        found = (ROOT / relative).is_file()
        ok = ok and found
        print(f"{relative}: {'available' if found else 'missing'}")
    if not ok:
        print("Install classification requirements and check the listed data paths.")
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("command", choices=(*COMMANDS, "doctor", "check"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        parser.print_help()
        print("Run python run.py <command> --help for that tool's options.")
        return 0
    args = parser.parse_args()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    if args.command == "doctor":
        argparse.ArgumentParser(prog="run.py doctor", description=doctor.__doc__).parse_args(args.arguments)
        return doctor()
    if args.command == "check":
        checks = argparse.ArgumentParser(prog="run.py check")
        checks.add_argument("--browser", action="store_true",
                            help="Include headless browser integration")
        options = checks.parse_args(args.arguments)
        suites = [
            ("classification", ["-m", "unittest", "discover", "-s",
             "failure_classification/tests", "-t", ".", "-q"]),
            ("annotation", ["annotate_server/check.py"]),
            ("judge", ["-m", "unittest", "discover", "-s", "judge_run", "-q"]),
        ]
        if options.browser:
            suites[1][1].append("--browser")
        outcomes = []
        for name, command in suites:
            result = subprocess.run(
                [sys.executable, "-B", *command],
                cwd=ROOT, env=env)
            outcomes.append(result.returncode)
            print(f"{name}: exit {result.returncode}", flush=True)
        return 1 if any(outcomes) else 0
    arguments = args.arguments
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    return subprocess.call([sys.executable, "-B", *COMMANDS[args.command], *arguments],
                           cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
