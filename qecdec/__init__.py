"""Hardwired QEC decoder: simulation, baselines, evaluation, and (later) the NN decoder.

See docs/PLAN.md for the plan. Phase 1 modules:

- `qecdec.sim`: Stim circuits and seeded syndrome sampling.
- `qecdec.baselines`: the PyMatching baseline decoder.
- `qecdec.evaluate`: logical error rates, error bars, same-shot evaluation, Sinter sweeps.
- `qecdec.reference`: the docs/PLAN.md §2 reference table, as exact counts.
"""
