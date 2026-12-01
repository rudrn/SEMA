import asyncio
import json
import os
import sys
from typing import Protocol

from .worker import MAX_OUTPUT


class MathExecutor(Protocol):
    async def __call__(self, payload: dict, timeout: float) -> dict: ...


class MathProcess:
    async def __call__(self, payload: dict, timeout: float) -> dict:
        environment = {
            key: os.environ[key]
            for key in (
                "PATH",
                "LANG",
                "LC_ALL",
                "SYSTEMROOT",
                "WINDIR",
            )
            if key in os.environ
        }
        launcher = asyncio.create_task(
            asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "sema.application.worker",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=environment,
            )
        )
        process = None
        try:
            async with asyncio.timeout(timeout):
                process = await asyncio.shield(launcher)
                if (
                    payload.get("action") == "solve"
                    and payload.get("trial", {}).get("operation", "solve") == "solve"
                    and timeout >= 2
                ):
                    # Cooperative algebra cutoff leaves a margin for evidence and
                    # verification. The process deadline remains authoritative.
                    payload = {
                        **payload,
                        "branch_seconds": timeout * 0.50,
                        "verification_seconds": timeout * 0.70,
                    }
                output, _ = await process.communicate(json.dumps(payload).encode())
            if process.returncode == 0 and len(output) <= MAX_OUTPUT:
                result = json.loads(output)
                if isinstance(result, dict):
                    return result
        except TimeoutError:
            return {
                "status": "timeout",
                "reason": "mathematical tool time limit reached",
            }
        except (OSError, UnicodeError, ValueError):
            pass
        finally:
            if process is None and not launcher.cancelled():
                try:
                    process = await launcher
                except OSError:
                    pass
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                # Drain the pipe as well as reaping the process.
                await process.communicate()
        return {
            "status": "inconclusive",
            "reason": "mathematical worker exited without a result",
        }
