"""Reference numbers for the table in docs/PLAN.md, §2 "Reference numbers (measured)".

Samples the rotated surface code (memory-Z, rounds = distance) under circuit-level
depolarizing noise with Stim, decodes with PyMatching, and prints per (d, p):
  - number of detectors (NN input width)
  - PyMatching logical error rate per shot
  - fraction of shots with zero detection events ("trivial")
  - Stim sampling time and PyMatching batch decode throughput (us/shot, amortized;
    not single-shot latency)

Originally run with Stim 1.16.0 and PyMatching 2.4.0 on Python 3.14, Apple Silicon Mac.
LER and trivial fractions are deterministic given the seed; timings depend on the machine.

Usage (from the repo root):
    uv run reference/baseline_numbers.py
or without uv:
    pip install -r requirements.txt
    python reference/baseline_numbers.py
"""

import stim, pymatching, numpy as np, time
for d in (3, 5):
    for p in (0.001, 0.003, 0.005, 0.01):
        c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
            after_clifford_depolarization=p, after_reset_flip_probability=p,
            before_measure_flip_probability=p, before_round_data_depolarization=p)
        
        shots = 1_000_000
        t = time.time()

        dets, obs = c.compile_detector_sampler(seed=1).sample(shots, separate_observables=True)

        ts = time.time() - t
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        t = time.time()

        pred = m.decode_batch(dets)
        td = time.time() - t
        ler = np.mean(pred[:, 0] != obs[:, 0])
        trivial = np.mean(~dets.any(axis=1))
        
        print(f"d={d} p={p} dets={c.num_detectors} LER={ler:.2e} trivial={trivial:.2f} sample={ts:.2f}s decode={td/shots*1e6:.2f}us/shot")
