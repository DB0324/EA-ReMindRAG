import sys
import json
import runpy
import urllib.request
from pathlib import Path

# Preserve the existing 600-second timeout override.
previous = (
    Path(__file__).resolve().parents[1]
    / "runtime_overrides"
    / "sitecustomize.py"
)

runpy.run_path(str(previous))

target = [
    "--worker",
    "28",
    "original",
    "build",
    "0",
    "5ab1cdf8554299722f9b4c84"
]

if sys.argv[1:] == target:

    previous_urlopen = urllib.request.urlopen

    def recovery_urlopen(url, *args, **kwargs):

        if (
            isinstance(url, urllib.request.Request)
            and url.full_url.endswith("/api/chat")
            and url.data
        ):

            payload = json.loads(url.data)
            options = payload.get("options", {})

            if options.get("num_predict") == 4096:

                options["num_ctx"] = 16384
                options["num_predict"] = 8192

                payload["options"] = options

                url.data = json.dumps(
                    payload
                ).encode("utf-8")

                print(
                    "[Q28 recovery] "
                    "num_ctx=16384, num_predict=8192",
                    file=sys.stderr,
                    flush=True
                )

        return previous_urlopen(
            url, *args, **kwargs
        )

    urllib.request.urlopen = recovery_urlopen

    print(
        "[Q28 recovery] Targeted build override active",
        file=sys.stderr,
        flush=True
    )
