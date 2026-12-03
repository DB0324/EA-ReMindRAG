import argparse
import json
import shutil
import subprocess
import sys
import time

from datetime import datetime
from pathlib import Path


parser = argparse.ArgumentParser()

parser.add_argument("--split", default="main_independent")
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=100)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--min-free-gb", type=float, default=20)

args = parser.parse_args()

rows = json.loads(
    Path(
        f"artifacts/data/prepared/{args.split}.json"
    ).read_text()
)

assert 0 <= args.start < args.end <= len(rows)
assert 0 <= args.rounds <= 3

BASE = Path(
    f"artifacts/official_experiments_v1/{args.split}"
)

LOGDIR = Path(
    f"artifacts/logs/official_batch/{args.split}"
)

LOGDIR.mkdir(parents=True, exist_ok=True)

events = LOGDIR / "batch_events.jsonl"


def log_event(record):

    record["timestamp"] = datetime.now().isoformat()

    with events.open("a") as f:
        f.write(json.dumps(record) + "\n")


def is_complete(path, expected_id, mode, rnd):

    if not path.is_file():
        return False

    try:
        d = json.loads(path.read_text())

        return (
            d.get("status") == "complete"
            and d.get("id") == expected_id
            and d.get("round") == rnd
            and d.get("mode") == mode
        )

    except Exception:
        return False


def run_operation(index, mode, rnd):

    row = rows[index]

    folder = BASE / row["_id"]
    checkpoint = folder / f"R{rnd}"

    if mode == "build":
        marker = checkpoint / "build_record.json"

    elif mode == "train":
        marker = checkpoint / "training_record.json"

    else:
        marker = folder / f"test_R{rnd}.json"

    if is_complete(marker, row["_id"], mode, rnd):

        if mode == "test" or (
            checkpoint / "chroma_data" /
            "chroma.sqlite3"
        ).is_file():

            print(
                f"SKIP Q{index} {mode} R{rnd}: complete",
                flush=True
            )
            return True

    free_gb = shutil.disk_usage(".").free / 1024**3

    if free_gb < args.min_free_gb:
        raise RuntimeError(
            f"Insufficient disk space: {free_gb:.2f} GiB"
        )

    if mode in ["build", "train"] and checkpoint.exists():

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        quarantine = (
            folder / f"incomplete_R{rnd}_{stamp}"
        )

        checkpoint.rename(quarantine)

        print(
            "Preserved incomplete checkpoint:",
            quarantine,
            flush=True
        )

    question_logs = LOGDIR / f"q{index:03d}"
    question_logs.mkdir(exist_ok=True)

    logfile = question_logs / f"{mode}_R{rnd}.log"

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "repro.scripts.official_experiment",
        "--mode", mode,
        "--split", args.split,
        "--index", str(index),
        "--round", str(rnd)
    ]

    print(
        f"START Q{index} {mode} R{rnd}",
        flush=True
    )

    start = time.monotonic()

    with logfile.open("a") as f:

        f.write("\n" + datetime.now().isoformat() + "\n")
        f.flush()

        result = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT
        )

    success = (
        result.returncode == 0
        and is_complete(marker, row["_id"], mode, rnd)
    )

    log_event({
        "index": index,
        "id": row["_id"],
        "mode": mode,
        "round": rnd,
        "success": success,
        "returncode": result.returncode,
        "elapsed_seconds": time.monotonic()-start,
        "logfile": str(logfile)
    })

    print(
        f"{'DONE' if success else 'FAILED'} "
        f"Q{index} {mode} R{rnd}",
        flush=True
    )

    if not success:
        print("Inspect:", logfile, flush=True)

    return success


completed = []
failed = []

for index in range(args.start, args.end):

    print(
        f"\n===== QUESTION {index}/{args.end-1} =====",
        flush=True
    )

    operations = [
        ("build", 0),
        ("test", 0)
    ]

    for rnd in range(1, args.rounds+1):

        operations.extend([
            ("train", rnd),
            ("test", rnd)
        ])

    success = True

    for mode, rnd in operations:

        if not run_operation(index, mode, rnd):
            success = False
            break

    if success:
        completed.append(index)
    else:
        failed.append(index)

    print(
        f"Completed: {len(completed)} | "
        f"Failed: {len(failed)}",
        flush=True
    )

report = {
    "split": args.split,
    "start": args.start,
    "end": args.end,
    "rounds": args.rounds,
    "completed": completed,
    "failed": failed
}

(LOGDIR / "batch_summary.json").write_text(
    json.dumps(report, indent=2)
)

print("\n===== BATCH SUMMARY =====")
print(json.dumps(report, indent=2))

sys.exit(1 if failed else 0)
