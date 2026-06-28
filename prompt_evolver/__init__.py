"""Prompt Evolver — automated prompt builder/refiner engine.

Evaluates an instruction artifact against a run folder's tests, judges the
results, and iteratively refines it toward a target fitness. The CLI entrypoint
is `prompt_evolver.cli:main` (the `evolve` command).
"""

__version__ = "0.0.0"
