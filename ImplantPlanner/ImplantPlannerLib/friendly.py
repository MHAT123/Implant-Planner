"""Plain-language error messages.

Every exception that reaches the user goes through ``explain``: the dentist sees what
went wrong and what to do, never a Python traceback. The technical detail is kept for
the debug log (``technical``).
"""

from __future__ import annotations

import errno
import traceback


class PlannerError(Exception):
    """An error whose message is already written for the clinician."""


def explain(exc: BaseException, doing: str = "") -> str:
    """One or two sentences: what failed and what to do next."""
    where = f" while {doing}" if doing else ""
    if isinstance(exc, PlannerError):
        return str(exc)
    if isinstance(exc, MemoryError):
        return (f"The computer ran out of memory{where}. Close other programs and run again; "
                "if it keeps happening, use a computer with at least 16 GB of RAM.")
    if isinstance(exc, FileNotFoundError):
        name = getattr(exc, "filename", None) or str(exc)
        return f"A file was not found{where}: {name}. Check that it has not been moved or renamed."
    if isinstance(exc, PermissionError):
        name = getattr(exc, "filename", None) or ""
        return (f"No permission to read or write {name or 'a file'}{where}. Choose an output folder you can "
                "write to (for example in Documents) and close any program that has the file open.")
    if isinstance(exc, IsADirectoryError):
        return f"A folder was given where a file was expected{where}: {getattr(exc, 'filename', exc)}."
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return f"The disk is full{where}. Free some space (a case needs about 2 GB) and run again."
    if isinstance(exc, KeyboardInterrupt):
        return "Stopped by the user."
    if type(exc).__name__ in ("OutOfMemoryError",) or "CUDA out of memory" in str(exc):
        return (f"The graphics card ran out of memory{where}. Run again with the AI device set to CPU "
                "(slower, same result).")
    if isinstance(exc, ValueError) and str(exc):
        return f"{str(exc).rstrip('.')}{where}."
    return (f"Something unexpected went wrong{where} ({type(exc).__name__}: {exc}). The details are in "
            "run_debug.log in the output folder; please send that file with the question.")


def technical(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
