"""Phase 0 smoke test: train a toy PyTorch MLP.

The task is shaped like the real decoder's: 24 binary inputs (the number of detectors at
d=3), one logit out. The target is the parity of three fixed input bits, which a linear
model can't learn, so passing shows the hidden layer trains. Batches are sampled fresh
each step, as the real training will do with Stim. Exits nonzero if test accuracy < 99%.

    uv run python smoke/torch_toy.py
"""

import sys
import time

import torch
import torch.nn as nn

N_IN, PARITY_BITS = 24, (0, 7, 19)
STEPS, BATCH, P_ONE = 2000, 256, 0.5


def batch(n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = (torch.rand(n, N_IN, generator=gen) < P_ONE).float()
    y = x[:, list(PARITY_BITS)].sum(dim=1).remainder(2)
    return x, y


def main() -> int:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = nn.Sequential(nn.Linear(N_IN, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    t0 = time.time()
    for step in range(STEPS):
        x, y = batch(BATCH, gen)
        loss = loss_fn(model(x).squeeze(1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == STEPS - 1:
            print(f"step {step:4d}  loss {loss.item():.4f}")
    train_s = time.time() - t0

    model.eval()
    with torch.no_grad():
        x, y = batch(100_000, torch.Generator().manual_seed(1))
        acc = ((model(x).squeeze(1) > 0).float() == y).float().mean().item()

    print(f"torch {torch.__version__}, CPU training {train_s:.1f}s, "
          f"MPS available: {torch.backends.mps.is_available()}")
    if acc < 0.99:
        print(f"FAIL: torch toy, test accuracy {acc:.4f} < 0.99")
        return 1
    print(f"PASS: torch toy, test accuracy {acc:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
