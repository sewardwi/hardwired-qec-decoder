"""Hardwired QEC decoder: simulation, baselines, evaluation, and the NN decoder.

See docs/PLAN.md for the plan.

Phase 1:
- `qecdec.sim`: Stim circuits under SI1000 (the default) or uniform noise, and seeded sampling.
- `qecdec.baselines`: the shared `Decoder` interface; PyMatching (the target), correlated
  matching (a d=5 reference), and the d=3 lookup table (an accuracy reference).
- `qecdec.evaluate`: logical error rates, error bars, same-shot and paired comparisons,
  Sinter sweeps.
- `qecdec.reference`: reference PyMatching counts for both noise models (tests, sweep checks).

Phase 2:
- `qecdec.data`: per-noise-model experiment settings, fresh training batches, fixed test sets.
- `qecdec.models`: the float MLP, and `NNDecoder`, which runs it behind the `Decoder` interface.
- `qecdec.train`: training configs, the training loop, and checkpoints.
"""
