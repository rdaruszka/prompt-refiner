"""Progress reporting.

The loop emits structured events to a `Reporter`; the reporter decides how to
present them. Two implementations:

- `LiveReporter` — a Rich live panel that updates in place: current generation,
  candidates done/total, each running candidate's sample progress, best fitness,
  cost, and rate-limit alerts. Used on an interactive TTY.
- `ConsoleReporter` — plain line-by-line logging. Used when output isn't a TTY
  (pipes, CI) or when `--plain` is passed.

Event methods are all called from the loop thread that drives the shared sample
pool, but Rich's own refresh thread renders concurrently, so the live reporter
still guards its state with a lock.
"""

import contextlib
import threading
import time
from collections import deque

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

from rich.box import ROUNDED
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _short(candidate_id: str) -> str:
    """`gen02-v3-20260628T...` -> `gen02-v3`."""
    parts = candidate_id.split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else candidate_id


def _bar(done: int, total: int, width: int = 12) -> str:
    if total <= 0:
        return "░" * width
    filled = round(width * done / total)
    return "█" * filled + "░" * (width - filled)


class Reporter:
    """No-op base; the loop calls these regardless of presentation."""

    def live(self):
        return contextlib.nullcontext()

    def on_start(self, *, experiment, test_names, samples_per_candidate, iterations, resume): ...
    def on_resume(self, *, best_id, best_fitness, generations_done, total_cost): ...
    def on_refine(self, *, gen, n_variants): ...
    def on_generation_start(self, *, gen, n_candidates): ...
    def on_candidate_start(self, *, candidate_id, sample_total): ...
    def on_sample_done(self, *, candidate_id, test_name, sample_index, sample_count,
                       score, is_error, rate_limited): ...
    def on_candidate_done(self, *, candidate_id, fitness, cost_usd): ...
    def on_generation_done(self, *, gen, best_fitness, improved): ...
    def on_message(self, text): ...
    def on_finish(self, *, result): ...


class ConsoleReporter(Reporter):
    """Plain logging — preserves the old line-by-line output."""

    def on_start(self, *, experiment, test_names, samples_per_candidate, iterations, resume):
        print(f"run folder : {experiment.folder}")
        print(f"candidate  : {experiment.name}")
        print(f"models     : subject={experiment.subject_model}  judge={experiment.judge_model}  "
              f"optimizer={experiment.optimizer_model}")
        print(f"tests      : {len(test_names)} ({', '.join(test_names)})  |  "
              f"{samples_per_candidate} samples/candidate")
        print(f"stop       : max_iterations={iterations}  target_fitness={experiment.target_fitness:g}")
        print("=" * 64)

    def on_resume(self, *, best_id, best_fitness, generations_done, total_cost):
        print(f"resuming from {best_id}: fitness {best_fitness:.2f}, "
              f"{generations_done} generation(s) done, ${total_cost:.4f} spent")

    def on_refine(self, *, gen, n_variants):
        print(f"gen {gen}: refining survivors -> {n_variants} variants")

    def on_candidate_start(self, *, candidate_id, sample_total):
        print(f"   [{candidate_id}] evaluating ({sample_total} samples)")

    def on_sample_done(self, *, candidate_id, test_name, sample_index, sample_count,
                       score, is_error, rate_limited):
        tags = (" [ERR]" if is_error else "") + (" [RATE-LIMIT]" if rate_limited else "")
        print(f"      [{_short(candidate_id)}] {test_name} {sample_index}/{sample_count}{tags} "
              f"score={score:g}")
        if rate_limited:
            print(f"   !! RATE LIMIT hit during {candidate_id} — continuing")

    def on_candidate_done(self, *, candidate_id, fitness, cost_usd):
        print(f"   [{_short(candidate_id)}] complete: fitness {fitness:.2f}")

    def on_generation_done(self, *, gen, best_fitness, improved):
        print(f"gen {gen}: champion {best_fitness:.2f} "
              f"({'improved' if improved else 'no improvement'})")

    def on_message(self, text):
        print(f"   {text}")

    def on_finish(self, *, result):
        print("=" * 64)
        for g in result.generations:
            mark = "*" if g.improved else " "
            print(f"  {mark} gen {g.index:<2} fitness={g.fitness:6.2f}  ${g.cost_usd:.4f}  {g.candidate_id}")
        print("-" * 64)
        print(f"STOPPED    : {result.stop_reason}")
        print(f"BEST       : {result.best_fitness:.2f}  ({result.best_id})")
        print(f"total      : {result.total_runs} runs, ${result.total_cost_usd:.4f}")


class LiveReporter(Reporter):
    """Rich live panel that fills the terminal and updates in place."""

    def __init__(self):
        self._lock = threading.Lock()
        self._header = ""
        self._sub = ""
        self._iterations = 0
        self._gen = 0
        self._gen_total = 0          # candidates expected this generation
        self._candidates: dict[str, dict] = {}   # cid -> {done,total,fitness,status}
        self._best_fitness = 0.0
        self._best_id = "—"
        self._total_cost = 0.0
        self._total_runs = 0
        self._rate_limits = 0
        self._history: list[tuple[int, float, bool]] = []
        self._messages: deque[str] = deque(maxlen=4)
        self._stop_reason = None
        self._phase: str | None = None       # a long blocking step, e.g. refining
        self._phase_start = 0.0

    def live(self):
        return Live(self, refresh_per_second=8, transient=False)

    # --- events -----------------------------------------------------------
    def on_start(self, *, experiment, test_names, samples_per_candidate, iterations, resume):
        with self._lock:
            self._header = f"Prompt Evolver — {experiment.name}"
            budget = []
            if experiment.max_cost_usd is not None:
                budget.append(f"${experiment.max_cost_usd:g}")
            if experiment.max_total_runs is not None:
                budget.append(f"{experiment.max_total_runs} runs")
            self._sub = (
                f"subject={experiment.subject_model}  judge={experiment.judge_model}  "
                f"optimizer={experiment.optimizer_model}\n"
                f"tests: {', '.join(test_names)} ({samples_per_candidate} samples each)   "
                f"target={experiment.target_fitness:g}   parallel={experiment.max_parallel_runs}   "
                f"budget={'/'.join(budget) or 'none'}"
            )
            self._iterations = iterations

    def on_resume(self, *, best_id, best_fitness, generations_done, total_cost):
        with self._lock:
            self._best_id, self._best_fitness = best_id, best_fitness
            self._total_cost = total_cost
            self._messages.append(f"resumed from {_short(best_id)} after {generations_done} gen(s)")

    def on_refine(self, *, gen, n_variants):
        with self._lock:
            self._gen = gen
            self._phase = f"refining survivors → {n_variants} variants"
            self._phase_start = time.monotonic()
            self._messages.append(f"gen {gen}: {self._phase}")

    def on_generation_start(self, *, gen, n_candidates):
        with self._lock:
            self._phase = None  # variants now have their own progress rows
            self._gen = gen
            self._gen_total = n_candidates
            self._candidates = {}

    def on_candidate_start(self, *, candidate_id, sample_total):
        with self._lock:
            self._candidates[candidate_id] = {
                "done": 0, "total": sample_total, "fitness": None,
                "status": "running", "start": time.monotonic(),
            }

    def on_sample_done(self, *, candidate_id, test_name, sample_index, sample_count,
                       score, is_error, rate_limited):
        with self._lock:
            self._total_runs += 1
            cand = self._candidates.get(candidate_id)
            if cand:
                cand["done"] += 1
            if rate_limited:
                self._rate_limits += 1
                self._messages.append(f"⚠ rate limit during {_short(candidate_id)}")

    def on_candidate_done(self, *, candidate_id, fitness, cost_usd):
        with self._lock:
            self._total_cost += cost_usd
            cand = self._candidates.get(candidate_id)
            if cand:
                cand["fitness"] = fitness
                cand["status"] = "done"
            if fitness > self._best_fitness:
                self._best_fitness, self._best_id = fitness, candidate_id

    def on_generation_done(self, *, gen, best_fitness, improved):
        with self._lock:
            self._history.append((gen, best_fitness, improved))

    def on_message(self, text):
        with self._lock:
            self._messages.append(text)

    def on_finish(self, *, result):
        with self._lock:
            self._phase = None
            self._stop_reason = result.stop_reason
            self._best_fitness = result.best_fitness
            self._best_id = result.best_id
            self._total_cost = result.total_cost_usd
            self._total_runs = result.total_runs

    # --- rendering --------------------------------------------------------
    def __rich_console__(self, console, options):
        # Fill the whole terminal: pin the panel to the available height so it
        # occupies the full screen instead of growing to fit its content.
        # Content stays top-anchored; any overflow is cropped to one screen
        # (no scroll jitter under Live).
        height = options.height or console.size.height
        with self._lock:
            now = time.monotonic()
            spin = _SPINNER[int(now * 10) % len(_SPINNER)]
            done = sum(1 for c in self._candidates.values() if c["status"] == "done")
            gen_line = Text()
            if self._stop_reason:
                gen_line.append(f"✓ FINISHED — {self._stop_reason}", style="bold green")
            else:
                gen_line.append(f"{spin} ", style="yellow")
                gen_line.append(f"Generation {self._gen}/{self._iterations}", style="bold")
                gen_line.append(f"    candidates {done}/{self._gen_total}  ")
                gen_line.append(_bar(done, self._gen_total))

            # A long blocking step (e.g. refining) fires no events — show a
            # spinner + elapsed clock so it's visibly working, not frozen.
            activity = None
            if self._phase and not self._stop_reason:
                elapsed = int(now - self._phase_start)
                activity = Text(f"{spin} {self._phase}  ({elapsed}s)", style="yellow")

            table = Table(box=None, expand=True, pad_edge=False)
            table.add_column("candidate", style="cyan", no_wrap=True)
            table.add_column("samples")
            table.add_column("progress")
            table.add_column("fitness", justify="right")
            for cid, c in self._candidates.items():
                if c["status"] == "done":
                    status = Text(f"{c['fitness']:.1f}", style="green")
                else:
                    status = Text(f"running… {int(now - c['start'])}s", style="yellow")
                table.add_row(
                    _short(cid),
                    f"{c['done']}/{c['total']}",
                    _bar(c["done"], c["total"]),
                    status,
                )

            hist = "  ".join(
                f"{'↑' if imp else '·'}{fit:.0f}" for _, fit, imp in self._history
            ) or "—"
            footer = Text()
            footer.append(f"best {self._best_fitness:.2f}", style="bold green")
            footer.append(f" ({_short(self._best_id)})   ")
            footer.append(f"runs {self._total_runs}   ${self._total_cost:.4f}")
            if self._rate_limits:
                footer.append(f"   ⚠ {self._rate_limits} rate-limit alert(s)", style="bold red")

            parts = [Text(self._sub, style="dim"), Text(""), gen_line]
            if activity is not None:
                parts.append(activity)
            if self._candidates:
                parts += [Text(""), table]
            parts += [Text(""), Text(f"history: {hist}", style="dim"), footer]
            for msg in self._messages:
                parts.append(Text(msg, style="dim italic"))

            panel = Panel(Group(*parts), title=self._header, box=ROUNDED,
                          padding=(1, 2), height=height)
        yield panel


def make_reporter(plain: bool) -> Reporter:
    return ConsoleReporter() if plain else LiveReporter()
