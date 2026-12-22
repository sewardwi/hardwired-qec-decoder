"""Training the float NN decoder (Phase 2).

Every batch is fresh Stim samples (`qecdec.data.TrainStream`), so `samples` counts
distinct training shots. Loss: binary cross-entropy on the logit. Optimizer: Adam, with a
short linear warmup and then cosine decay to zero.

    result = train(TrainConfig(width=64, depth=2, train_ps=(0.003,)))  # default noise model
    save_checkpoint("model.pt", result)
"""

import hashlib
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import stim
import torch
from torch import nn

from qecdec.data import TrainStream
from qecdec.models import MLP
from qecdec.sim import DEFAULT_NOISE


@dataclass(frozen=True)
class TrainConfig:
    width: int = 64
    depth: int = 2
    train_ps: tuple[float, ...] = (0.003,)
    noise: str = DEFAULT_NOISE  # a qecdec.sim noise model
    d: int = 3
    rounds: int | None = None  # defaults to d
    samples: int = 2**28  # total training shots, each used once
    batch: int = 8192
    lr: float = 1e-2  # peak learning rate (calibrated in Phase 2: 1e-2 beat 3e-3 and 3e-2)
    warmup: float = 0.02  # fraction of steps spent warming up
    seed: int = 0  # model initialization and training data

    @property
    def steps(self) -> int:
        return self.samples // self.batch

    @property
    def data_tag(self) -> str:
        ps = sorted(self.train_ps)
        if len(ps) == 1:
            return f"p{ps[0] * 100:g}"
        return f"mix{ps[0] * 100:g}-{ps[-1] * 100:g}"

    @property
    def name(self) -> str:
        """For example "d3-si1000-w64x2-p0.3" or "d3-uniform-w64x2-mix0.1-1"."""
        seed = f"-s{self.seed}" if self.seed else ""
        return f"d{self.d}-{self.noise}-w{self.width}x{self.depth}-{self.data_tag}{seed}"

    def to_dict(self) -> dict:
        out = asdict(self)
        out["train_ps"] = list(self.train_ps)
        return out

    def key(self) -> str:
        """Short hash of every setting, for cache file names."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:8]

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        return cls(**{**data, "train_ps": tuple(data["train_ps"])})


@dataclass
class TrainResult:
    config: TrainConfig
    model: MLP
    history: list[dict]  # running mean training loss, logged every `log_every` steps
    seconds: float


def lr_factor(step: int, steps: int, warmup: float) -> float:
    """Learning-rate multiplier: linear warmup, then cosine decay to zero."""
    w = max(1, int(warmup * steps))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def train(cfg: TrainConfig, *, log_every: int = 250) -> TrainResult:
    torch.manual_seed(cfg.seed)
    stream = TrainStream(cfg.d, cfg.train_ps, batch=cfg.batch, seed=cfg.seed, noise=cfg.noise,
                         rounds=cfg.rounds)
    model = MLP(stream.num_detectors, cfg.width, cfg.depth)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: lr_factor(step, cfg.steps, cfg.warmup))
    loss_fn = nn.BCEWithLogitsLoss()

    history, running, count = [], 0.0, 0
    start = time.perf_counter()
    model.train()
    for step, (x, y) in zip(range(cfg.steps), stream):
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        count += 1
        if (step + 1) % log_every == 0 or step + 1 == cfg.steps:
            history.append({"step": step + 1, "samples": (step + 1) * cfg.batch,
                            "loss": running / count})
            running, count = 0.0, 0
    model.eval()
    return TrainResult(cfg, model, history, time.perf_counter() - start)


def save_checkpoint(path: str | Path, result: TrainResult) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": 1,
        "arch": result.model.arch(),
        "state_dict": result.model.state_dict(),
        "config": result.config.to_dict(),
        "history": result.history,
        "train_seconds": result.seconds,
        # Plain strings only: torch.load(weights_only=True) rejects torch's version class.
        "versions": {"torch": str(torch.__version__), "stim": str(stim.__version__),
                     "python": platform.python_version()},
        "machine": platform.machine(),
    }, path)


def train_and_save(cfg_dict: dict, path: str, threads: int = 1) -> str:
    """Process-pool entry point: train one config on `threads` CPU threads and save it.

    Small MLPs train no faster on several threads, so sweeps run one run per core.
    """
    torch.set_num_threads(threads)
    save_checkpoint(path, train(TrainConfig.from_dict(cfg_dict)))
    return path


def load_checkpoint(path: str | Path) -> tuple[MLP, dict]:
    """Returns (model in eval mode, the full checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = MLP(**ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt
