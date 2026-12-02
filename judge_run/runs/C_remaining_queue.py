#!/usr/bin/env python3
"""Queue the three prepared multi-turn runs after the current Vector job.

Start from a terminal with OPENROUTER_API_KEY configured. Credentials stay in
the process environment. --dry-run validates inputs without paid requests.
"""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RUNS = Path(__file__).resolve().parent
HERE = RUNS.parent
sys.path.insert(0, str(HERE))
import judge_mtrag
from prepare_input import prepare_records
from queue_remaining_judges import process_identity, publish_recovery

BACKENDS = ("HippoRag", "Raptor", "SelfRAG")
LOG = RUNS / "C_remaining_judges.log"


def arguments(folder):
    return ["--input", str(folder / "input.json"),
            "--base-url", "https://openrouter.ai/api/v1",
            "--model", "qwen/qwen3-32b",
            "--reasoning-max-tokens", "4096", "--max-tokens", "8192",
            "--mtrag-threshold", "0.7", "--turn-checkpoints"]


def state(folder):
    args = judge_mtrag.parse_args([*arguments(folder), "--dry-run"])
    _, records = judge_mtrag.load_records(args.input)
    judge_mtrag.check_inputs(records)
    canonical = folder / "out.mtrag.json"
    candidates = ([canonical] if canonical.exists() else []) + sorted(
        folder.glob("out.mtrag.recovery_*.json"))
    best, count = None, 0
    for candidate in candidates:
        args.resume_from = candidate
        completed = judge_mtrag.load_completed_for_resume(args, records)
        if best is None or len(completed) > count:
            best, count = candidate, len(completed)
    return best, count, len(records)


def validate():
    for backend in BACKENDS:
        folder = RUNS / ("C_" + backend + "_q3_32b")
        expected = prepare_records(HERE.parent / "dataset" / "multi-turn" / (backend + ".jsonl"))
        if json.loads((folder / "input.json").read_text()) != expected:
            raise ValueError("Prepared input differs from source: " + backend)
        _, count, total = state(folder)
        print(f"Validated {backend}: {count}/{total} complete", flush=True)


def worker(watched):
    print("Queue: HippoRAG -> RAPTOR -> SelfRAG; qwen/qwen3-32b; threshold=0.7; budgets=4096/8192", flush=True)
    if watched:
        print("Waiting for Vector processes: " + ", ".join(str(pid) for pid, _ in watched), flush=True)
    while any(process_identity(pid) == identity for pid, identity in watched):
        time.sleep(15)
    validate()
    failures = []
    for backend in BACKENDS:
        folder = RUNS / ("C_" + backend + "_q3_32b")
        source, count, total = state(folder)
        for attempt in range(1, 4):
            if count == total:
                break
            print(f"{backend}: {count}/{total} complete; pass {attempt}/3", flush=True)
            output = folder / ("out.mtrag.recovery_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
            command = [sys.executable, "-B", str(HERE / "judge_mtrag.py"),
                       *arguments(folder), "--api-key-env", "OPENROUTER_API_KEY",
                       "--output", str(output)]
            if source is not None:
                command += ["--resume-from", str(source)]
            result = subprocess.run(command, cwd=HERE, check=False)
            if result.returncode not in (0, 1):
                raise RuntimeError(f"{backend} judge exited {result.returncode}")
            source, count, total = state(folder)
        if count == total:
            publish_recovery(folder, source)
            print(f"Verified complete: {backend} ({count}/{total})", flush=True)
        else:
            failures.append(backend)
            print(f"INCOMPLETE: {backend} ({count}/{total}); progress saved; continuing queue", flush=True)
    if failures:
        raise RuntimeError("Rerun queue to recover remaining work: " + ", ".join(failures))
    print("Queue finished: all three datasets verified complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--watch", action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dry_run:
        validate()
        return
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Set OPENROUTER_API_KEY in the launching terminal. No queue started.")
    if args.worker:
        worker([(int(value.split(":")[0]), value.split(":")[1]) for value in args.watch])
        return
    validate()
    with (RUNS / ".C_remaining_judges.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        command = [sys.executable, "-B", str(Path(__file__).resolve()),
                   "--worker", "--lock-fd", str(lock.fileno())]
        for pid in args.wait_pid:
            identity = process_identity(pid)
            if identity is not None:
                command += ["--watch", f"{pid}:{identity}"]
        with LOG.open("a") as log:
            process = subprocess.Popen(command, cwd=HERE, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=(lock.fileno(),))
        print(f"Background queue PID: {process.pid}\nLog: {LOG}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Queue stopped: " + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
