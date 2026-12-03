import argparse
import datetime
import fcntl
import json
import re
from pathlib import Path

import ea_remindrag_stage10 as s


def record_event(event):

    event["timestamp"] = (
        datetime.datetime.now()
        .astimezone().isoformat()
    )

    path = s.OUT / "supervisor_events.jsonl"

    with path.open("a") as f:
        f.write(json.dumps(event) + "\n")


def recoverable_error(exc):

    match = re.fullmatch(
        r"Process failed \(1\): inspect (.+)",
        str(exc)
    )

    if not match:
        return None

    log = Path(match.group(1)).resolve()

    if log.parent != (s.OUT / "logs").resolve():
        return None

    if not log.is_file():
        return None

    text = log.read_text(errors="replace")

    latest = text.rsplit(
        "[Runtime override] Ollama chat timeout:",
        1
    )[-1]

    lines = latest.strip().splitlines()

    if not lines:
        return None

    last = lines[-1]

    if not last.startswith("RuntimeError:"):
        return None

    if "failed after" not in last:
        return None

    if "Ollama generation ended: length" in last:
        return "generation_length_limit"

    if "timed out" in last.lower():
        return "ollama_timeout"

    return None


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=100
    )

    parser.add_argument(
        "--defer",
        type=int,
        nargs="*",
        default=[]
    )

    args = parser.parse_args()

    s.require(
        1 <= args.limit <= s.N,
        "Invalid benchmark limit"
    )

    s.s6.tests()
    s.ab.unit_test()

    s.require(
        s.s6.GAMMA == .05
        and s.s6.BETA == .15,
        "Frozen ranking parameters changed"
    )

    s.OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    with (s.OUT / ".lock").open("a") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        rows = s.prepare()

        from repro.config import load_config
        from repro.adapter import OpenAIAdapter
        from repro.core.embeddings import EmbeddingModel

        cfg = load_config(str(s.CONFIG))

        emb = EmbeddingModel(
            cfg["embedding"]["name"],
            cfg["embedding"]["device"]
        )

        s.require(
            emb.backend == "nomic",
            "Real Nomic embeddings required"
        )

        model = OpenAIAdapter(
            cfg["model"],
            cfg["experiment"]["retries"]
        )

        s.s8.OUT = s.OUT / "answer_cache"

        records = []
        audits = []
        deferred = []

        for index, row in enumerate(
            rows[:args.limit]
        ):

            ident = row["_id"]

            marker = (
                s.OUT / "records" /
                ident / "completed.json"
            )

            if index in args.defer and not marker.exists():

                event = {
                    "index": index,
                    "id": ident,
                    "status": "deferred",
                    "reason": "known_unresolved_failure"
                }

                deferred.append(event)
                record_event(event)

                print(
                    f"DEFER Q{index}: known failure",
                    flush=True
                )

                continue

            try:

                result, audit = s.process(
                    index, row, emb, model
                )

            except RuntimeError as exc:

                reason = recoverable_error(exc)

                if reason is None:
                    raise

                event = {
                    "index": index,
                    "id": ident,
                    "status": "deferred",
                    "reason": reason,
                    "error": str(exc)
                }

                deferred.append(event)
                record_event(event)

                print(
                    f"DEFER Q{index}: {reason}",
                    flush=True
                )

                continue

            s.require(
                len(result) == 7,
                f"Unexpected prediction count Q{index}"
            )

            records.extend(result)
            audits.append(audit)

            s.s1.save(
                s.OUT / "partial_predictions.json",
                records
            )

            print(
                f"COMPLETED: {len(audits)}/{args.limit}"
                f" | Q{index}"
                f" | Deferred: {len(deferred)}",
                flush=True
            )

        s.s1.save(
            s.OUT / "supervisor_deferred.json",
            deferred
        )

        print("\n===== SUPERVISOR SUMMARY =====")
        print("Completed:", len(audits))
        print("Deferred:", len(deferred))
        print("Predictions:", len(records))

        if deferred:

            print(
                "INCOMPLETE BENCHMARK: recovery required."
            )

            print(
                "Deferred indices:",
                [d["index"] for d in deferred]
            )

            print("Final statistical summary not generated.")

            return 2

        s.require(
            len(audits) == args.limit,
            "Incomplete question coverage"
        )

        s.require(
            len(records) == args.limit * 7,
            "Incomplete method coverage"
        )

        s.summarize(
            records,
            audits,
            args.limit
        )

        print("BENCHMARK COMPLETE")

        return 0


if __name__ == "__main__":
    raise SystemExit(main())
