"""Collect complete messages from a bounded, isolated worker."""

from collections.abc import Callable
from multiprocessing import get_context
import os
import sys
from time import monotonic


def run_stream(worker: Callable, args: tuple, timeout: float, *, done_tag: str = "done"):
    if timeout <= 0:
        return (), True
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    # Spawn needs an importable main module. Interactive POSIX sessions can use fork instead.
    context = get_context("fork" if os.name == "posix" and (not main or main.startswith("<")) else "spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=worker, args=(sender, *args), daemon=True)
    items = []
    expired = False
    deadline = monotonic()+timeout
    try:
        process.start()
        sender.close()
        while True:
            remaining = deadline-monotonic()
            if remaining <= 0 or not receiver.poll(remaining):
                expired = True
                break
            try:
                item = receiver.recv()
            except EOFError:
                break
            items.append(item)
            if item[0] == done_tag:
                break
    finally:
        sender.close()
        receiver.close()
        if process.pid is not None:
            process.join(timeout=0.025)
            if process.is_alive():
                process.terminate()
                process.join(timeout=0.15)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    return tuple(items), expired
