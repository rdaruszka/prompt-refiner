"""Dry-run mode.

A process-wide toggle that makes every LLM call a fake: instead of spawning
`claude`, the subject/judge/refiner sleep a random 1-5s and return plausible
placeholder results. This exercises the whole loop and the live UI end to end
without spending a single token. Enable it once at startup (the CLI's
`--dry-run` flag); the call sites check `enabled()`.
"""

import random
import time

_ENABLED = False


def enable() -> None:
    global _ENABLED
    _ENABLED = True


def enabled() -> bool:
    return _ENABLED


def sleep() -> None:
    """Stand in for the latency of a real LLM call."""
    time.sleep(random.uniform(1.0, 5.0))


def fake_cost() -> float:
    """A small nonzero cost so cost/budget displays still move in dry runs."""
    return round(random.uniform(0.001, 0.02), 6)


def fake_tokens() -> int:
    """A plausible nonzero token count so the token budget moves in dry runs."""
    return random.randint(500, 5000)
