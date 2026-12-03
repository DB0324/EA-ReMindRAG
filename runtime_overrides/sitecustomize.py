import os
import urllib.request

_original_urlopen = urllib.request.urlopen

def extended_urlopen(url, *args, **kwargs):

    target = getattr(url, "full_url", url)

    if (
        isinstance(target, str)
        and "/api/chat" in target
        and kwargs.get("timeout") == 180
    ):

        kwargs["timeout"] = 600

    return _original_urlopen(url, *args, **kwargs)

urllib.request.urlopen = extended_urlopen

print(
    "[Runtime override] Ollama chat timeout: 600 seconds",
    file=__import__("sys").stderr,
    flush=True
)
