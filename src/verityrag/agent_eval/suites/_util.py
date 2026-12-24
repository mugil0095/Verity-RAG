"""Small helpers shared by the suites."""
from __future__ import annotations

import time
from contextlib import contextmanager

from ..harness import Run, SuiteResult


@contextmanager
def timed(result: SuiteResult):
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result.seconds = round(time.perf_counter() - t0, 2)


def clip(text: str | None, n: int = 170) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def titles(run: Run) -> list[str]:
    if run.result is None:
        return []
    return sorted({c.title for c in run.result.evidence})[:4]


def failure(suite: str, task: str, question: str, expected: str, got: str, **extra) -> dict:
    """One failed task, with enough on it to read what happened."""
    return {"suite": suite, "task": task, "question": clip(question, 200), "expected": expected,
            "got": clip(got), **extra}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]
