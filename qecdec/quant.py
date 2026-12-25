"""Quantization-aware training and pruning (Phase 3).

`QuantMLP` is the Phase 2 MLP with Brevitas quantizers chosen so that the network is
exactly an integer circuit (`qecdec.golden` spells out that circuit):

- **Input:** the detection events, 0/1, passed through exactly (unsigned, scale 1).
- **Weights:** signed, symmetric ("narrow range": a b-bit weight is an integer in
  ±(2^(b-1) − 1), so 2 bits gives {−1, 0, 1}), with a power-of-two scale per layer, or
  per unit (`per_channel`), set from the largest weight it covers.
- **Biases:** integers at the accumulator's scale (input scale × weight scale).
- **Activations:** ReLU, then unsigned b-bit with a learned power-of-two scale, rounded
  *down*. Because every scale is a power of two, requantizing an accumulator is an
  arithmetic right shift and a clamp, with no multiplier and no rounding logic.
- **Output:** one accumulator; the decoder predicts a flip where it is positive.

Training (`train_quant`): QAT on fresh Stim samples, like Phase 2, starting from a Phase 2
float checkpoint or from scratch. Then, optionally, iterative magnitude pruning: prune the
smallest-magnitude hidden-layer weights (globally across layers) to each sparsity in the
schedule in turn, fine-tuning after each step. Every checkpoint along the way is saved, so
one run of a schedule (0.5, 0.6, ..., 0.9) yields a model at every sparsity level.

    cfg = QuantConfig(parent="results/si1000-cz-var/models/nn_float_<name>.pt",
                      weight_bits=4, act_bits=4, sparsity=(0.5, 0.7))
    for stage_cfg, path in train_quant(cfg, out_dir=Path("runs/quant")): ...
"""

import hashlib
import json
import math
import platform
import time
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import stim
import torch
from torch import nn
from torch.nn.utils import prune

from qecdec.data import TrainStream
from qecdec.golden import GoldenLayer, GoldenModel
from qecdec.train import TrainConfig, load_checkpoint, lr_factor

with warnings.catch_warnings():  # Brevitas imports print deprecation noise on new torch
    warnings.simplefilter("ignore")
    import brevitas.nn as qnn
    from brevitas.inject.enum import FloatToIntImplType, ScalingImplType
    from brevitas.quant import (
        Int8WeightPerTensorFixedPoint,
        Int32Bias,
        Uint8ActPerTensorFixedPoint,
    )


class BinaryInputQuant(Uint8ActPerTensorFixedPoint):
    """The detection events: unsigned at scale exactly 1, so 0 -> 0 and 1 -> 1.

    Declared 2 bits wide, not 1: QONNX exports a 1-bit quantizer as BipolarQuant, which
    means ±1, so hls4ml would misread the inputs. The values are only ever 0 and 1.
    """

    bit_width = 2
    scaling_impl_type = ScalingImplType.CONST
    # Brevitas's fixed-point scale is threshold / 2^bit_width, so threshold 4 gives scale 1.
    scaling_const = 4.0
    max_val = 4.0


class FloorActQuant(Uint8ActPerTensorFixedPoint):
    """Unsigned activations with a learned power-of-two scale, rounded down (floor).

    Floor makes requantization a plain arithmetic right shift. (Brevitas's default,
    round half to even, would need extra logic in hardware.) The bit width is set per
    layer.
    """

    float_to_int_impl_type = FloatToIntImplType.FLOOR


WEIGHT_QUANT = Int8WeightPerTensorFixedPoint  # narrow range, power-of-two scale from max |w|
BIAS_QUANT = Int32Bias  # scale = input scale × weight scale, so biases add to accumulators


class QuantMLP(nn.Module):
    """The Phase 2 MLP (`qecdec.models.MLP`) with Brevitas quantizers.

    Layer indices in `net` match the float MLP's, so its state dict loads directly
    (`load_float`).
    """

    def __init__(self, n_inputs: int, width: int, depth: int, weight_bits: int, act_bits: int,
                 per_channel: bool = False):
        super().__init__()
        if depth < 1 or width < 1:
            raise ValueError("width and depth must be at least 1")
        if weight_bits < 2 or act_bits < 1:
            raise ValueError("need weight_bits >= 2 (narrow range) and act_bits >= 1")
        self.n_inputs, self.width, self.depth = n_inputs, width, depth
        self.weight_bits, self.act_bits, self.per_channel = weight_bits, act_bits, per_channel
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.inp = qnn.QuantIdentity(act_quant=BinaryInputQuant, return_quant_tensor=True)
            layers: list[nn.Module] = []
            fan_in = n_inputs
            for _ in range(depth):
                layers += [self._linear(fan_in, width, quant_out=True),
                           qnn.QuantReLU(act_quant=FloorActQuant, bit_width=act_bits,
                                         return_quant_tensor=True)]
                fan_in = width
            layers.append(self._linear(fan_in, 1, quant_out=False))
        self.net = nn.Sequential(*layers)

    def _linear(self, fan_in: int, fan_out: int, *, quant_out: bool) -> nn.Module:
        return qnn.QuantLinear(fan_in, fan_out, bias=True, weight_quant=WEIGHT_QUANT,
                               weight_bit_width=self.weight_bits,
                               weight_scaling_per_output_channel=self.per_channel,
                               bias_quant=BIAS_QUANT, return_quant_tensor=quant_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """float [batch, n_inputs] of 0/1 -> logits [batch] (plain float tensor)."""
        out = self.net(self.inp(x))
        out = out.value if hasattr(out, "value") else out
        return out.squeeze(-1)

    def arch(self) -> dict:
        return {"n_inputs": self.n_inputs, "width": self.width, "depth": self.depth,
                "weight_bits": self.weight_bits, "act_bits": self.act_bits,
                "per_channel": self.per_channel}

    def linears(self) -> list[nn.Module]:
        return [m for m in self.net if isinstance(m, qnn.QuantLinear)]

    def relus(self) -> list[nn.Module]:
        return [m for m in self.net if isinstance(m, qnn.QuantReLU)]

    def load_float(self, float_model: nn.Module) -> None:
        """Copy a float MLP's weights and biases (same width and depth)."""
        state = {k: v for k, v in float_model.state_dict().items()
                 if k.endswith((".weight", ".bias"))}
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
        assert not [k for k in missing if k.endswith((".weight", ".bias"))], missing

    def to_golden(self) -> GoldenModel:
        """The integer network this model computes, for `qecdec.golden`.

        Call in eval mode, after training. Scales are read from the quantizers; every one
        must be an exact power of two.
        """
        if self.training:
            raise RuntimeError("call to_golden() in eval mode")
        layers = []
        in_exp, in_bits = 0, 1  # the input: scale 2^0, 1 bit
        relus = self.relus()
        constant_acts = self._constant_activations()
        with torch.no_grad():
            for i, lin in enumerate(self.linears()):
                qw = lin.quant_weight()
                weight = qw.int().to(torch.int64).numpy()
                scales = qw.scale.detach().double().flatten().numpy()
                w_exp = np.array([pow2_exponent(s) for s in np.broadcast_to(
                    scales, (weight.shape[0],))], dtype=np.int64)  # per unit
                acc_exp = in_exp + w_exp
                # Int32Bias: integer at the accumulator's scale, rounded half to even.
                bias = torch.round(lin.bias.detach().double()
                                   * torch.from_numpy(np.ldexp(1.0, acc_exp))).to(torch.int64)
                bias = bias.numpy()
                if i < len(relus):
                    act_quant = relus[i].act_quant
                    act_exp = pow2_exponent(float(act_quant.scale()))
                    act_bits = int(act_quant.bit_width())
                    shift = acc_exp - act_exp
                    # A unit whose weights were all pruned outputs a constant. Its per-unit
                    # weight scale collapses (Brevitas floors it at 2^-35), so its bias doesn't
                    # fit Int32Bias and gets clamped. Write the unit as what it computes: no
                    # shift, and the constant activation Brevitas produces as its bias.
                    dead = ~weight.any(axis=1)
                    shift[dead], acc_exp[dead] = 0, act_exp
                    bias[dead] = constant_acts[i][dead]
                else:
                    act_exp, act_bits, shift = None, None, None
                    dead = ~weight.any(axis=1)
                if np.abs(bias[~dead]).max(initial=0) >= 2**31 - 1:
                    raise ValueError(f"layer {i}: a bias doesn't fit Int32Bias")
                layers.append(GoldenLayer(weight=weight, bias=bias,
                                          weight_bits=self.weight_bits, in_bits=in_bits,
                                          shift=shift, act_bits=act_bits, acc_exp=acc_exp))
                if act_exp is not None:
                    in_exp, in_bits = act_exp, act_bits
        return GoldenModel(layers)


    def _constant_activations(self) -> list[np.ndarray]:
        """Each hidden layer's integer activations for an all-zero input (from Brevitas)."""
        acts: list[np.ndarray] = []
        hooks = [relu.register_forward_hook(lambda _m, _i, out: acts.append(
            (out.value / out.scale).round().to(torch.int64).flatten().numpy()))
            for relu in self.relus()]
        try:
            with torch.no_grad():
                self(torch.zeros(1, self.n_inputs))
        finally:
            for hook in hooks:
                hook.remove()
        return acts


def pow2_exponent(scale: float) -> int:
    """e such that scale == 2^-e exactly; raises if scale isn't a power of two."""
    mantissa, exp = math.frexp(scale)
    if mantissa != 0.5:
        raise ValueError(f"scale {scale!r} is not a power of two (a collapsed scale means a "
                         "layer whose units are all dead)")
    return 1 - exp


# --- Configs and training ---------------------------------------------------------------


@dataclass(frozen=True)
class QuantConfig:
    parent: str  # the Phase 2 float checkpoint: architecture, noise, training data, init
    weight_bits: int = 4
    act_bits: int = 4
    per_channel: bool = True  # one weight scale per unit (True) or per layer
    init: str = "float"  # "float": start from the parent's weights; "scratch": random init
    sparsity: tuple[float, ...] = ()  # pruning schedule; the last entry is this model's
    samples: int = 2**26  # QAT shots before pruning
    prune_samples: int = 2**25  # fine-tuning shots after each pruning step
    batch: int = 8192
    lr: float = 1e-2  # peak learning rate of each stage (warmup, then cosine decay)
    warmup: float = 0.02
    seed: int = 0

    def __post_init__(self):
        if self.init not in ("float", "scratch"):
            raise ValueError(f"init must be 'float' or 'scratch', not {self.init!r}")
        if list(self.sparsity) != sorted(set(self.sparsity)) or not all(
                0 < s < 1 for s in self.sparsity):
            raise ValueError("sparsity must be strictly increasing, each in (0, 1)")

    @property
    def parent_name(self) -> str:
        return Path(self.parent).stem.removeprefix("nn_float_")

    @property
    def final_sparsity(self) -> float:
        return self.sparsity[-1] if self.sparsity else 0.0

    @property
    def name(self) -> str:
        """For example "d3-si1000-cz-var-w16x3-mix0.05-0.5-w4a4-sp70"."""
        parts = [self.parent_name, f"w{self.weight_bits}a{self.act_bits}"]
        if not self.per_channel:
            parts.append("layerscale")
        if self.init == "scratch":
            parts.append("scratch")
        if self.sparsity:
            parts.append(f"sp{round(self.final_sparsity * 100)}")
        if self.seed:
            parts.append(f"s{self.seed}")
        return "-".join(parts)

    def stages(self) -> list["QuantConfig"]:
        """The configs of every checkpoint `train_quant` saves: unpruned, then each level."""
        return [replace(self, sparsity=self.sparsity[:k]) for k in range(len(self.sparsity) + 1)]

    def to_dict(self) -> dict:
        out = asdict(self)
        out["sparsity"] = list(self.sparsity)
        if not self.sparsity:
            del out["prune_samples"]  # unused, so it doesn't change the model
        return out

    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:8]

    @classmethod
    def from_dict(cls, data: dict) -> "QuantConfig":
        return cls(**{**data, "sparsity": tuple(data["sparsity"])})

    def stream_seed(self) -> int:
        """Training-data seed. It ignores the pruning schedule, so a schedule's prefix sees the
        same data as the full schedule, and it differs from the parent's (which used its
        own `seed`), so QAT sees fresh shots."""
        base = {k: v for k, v in self.to_dict().items() if k not in ("sparsity", "prune_samples")}
        digest = hashlib.sha256(("qecdec-qat|" + json.dumps(base, sort_keys=True)).encode())
        return int.from_bytes(digest.digest()[:8], "little")


def checkpoint_path(out_dir: Path, cfg: QuantConfig) -> Path:
    return Path(out_dir) / f"{cfg.name}-{cfg.key()}.pt"


def _prunable(model: QuantMLP) -> list[nn.Module]:
    """Hidden-layer weights. The output layer (one weight per last-layer unit) is kept."""
    return model.linears()[:-1]


def _apply_sparsity(model: QuantMLP, sparsity: float) -> None:
    """Mask the smallest-magnitude prunable weights, globally, to reach `sparsity`.

    Weights already pruned are exactly zero, so they stay pruned. Uses
    `torch.nn.utils.prune`, so masked weights stay zero during fine-tuning.
    """
    layers = _prunable(model)
    for layer in layers:
        if prune.is_pruned(layer):
            prune.remove(layer, "weight")
    with torch.no_grad():
        magnitudes = torch.cat([layer.weight.abs().flatten() for layer in layers])
        n_prune = round(sparsity * magnitudes.numel())
        order = torch.argsort(magnitudes, stable=True)
        keep = torch.ones_like(magnitudes, dtype=torch.bool)
        keep[order[:n_prune]] = False
    start = 0
    for layer in layers:
        n = layer.weight.numel()
        prune.custom_from_mask(layer, "weight", keep[start:start + n].view_as(layer.weight))
        start += n


def _bake_pruning(model: QuantMLP) -> None:
    for layer in _prunable(model):
        if prune.is_pruned(layer):
            prune.remove(layer, "weight")


def _fit(model: QuantMLP, stream, samples: int, cfg: QuantConfig, history: list[dict],
         stage: str, log_every: int) -> None:
    steps = samples // cfg.batch
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps, cfg.warmup))
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    running, count = 0.0, 0
    for step, (x, y) in zip(range(steps), stream):
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        count += 1
        if (step + 1) % log_every == 0 or step + 1 == steps:
            history.append({"stage": stage, "step": step + 1, "loss": running / count})
            running, count = 0.0, 0
    model.eval()


def build(cfg: QuantConfig) -> tuple[QuantMLP, TrainConfig]:
    """A fresh QuantMLP for `cfg`: the parent's weights (init "float") or random init."""
    torch.manual_seed(cfg.seed)
    parent, ckpt = load_checkpoint(cfg.parent)
    parent_cfg = TrainConfig.from_dict(ckpt["config"])
    model = QuantMLP(parent.n_inputs, parent.width, parent.depth, cfg.weight_bits, cfg.act_bits,
                     cfg.per_channel)
    if cfg.init == "float":
        model.load_float(parent)
    return model, parent_cfg


def train_quant(cfg: QuantConfig, out_dir: Path, *, log_every: int = 250,
                skip_existing: bool = True) -> list[tuple[QuantConfig, Path]]:
    """Train `cfg` and save a checkpoint at every stage (`cfg.stages()`).

    Returns [(stage config, checkpoint path)]. With `skip_existing`, a schedule whose final
    checkpoint already exists isn't retrained.
    """
    stages = cfg.stages()
    paths = [checkpoint_path(out_dir, s) for s in stages]
    if skip_existing and all(p.exists() for p in paths):
        return list(zip(stages, paths))
    model, parent_cfg = build(cfg)
    stream = iter(TrainStream(parent_cfg.d, parent_cfg.train_ps, batch=cfg.batch,
                              seed=cfg.stream_seed(), noise=parent_cfg.noise,
                              rounds=parent_cfg.rounds))
    history: list[dict] = []
    start = time.perf_counter()
    _fit(model, stream, cfg.samples, cfg, history, "qat", log_every)
    save_quant_checkpoint(paths[0], model, stages[0], parent_cfg, history,
                          time.perf_counter() - start)
    for level, stage_cfg, path in zip(cfg.sparsity, stages[1:], paths[1:]):
        _apply_sparsity(model, level)
        _fit(model, stream, cfg.prune_samples, cfg, history, f"sp{level:g}", log_every)
        _bake_pruning(model)
        save_quant_checkpoint(path, model, stage_cfg, parent_cfg, history,
                              time.perf_counter() - start)
    return list(zip(stages, paths))


def train_quant_entry(cfg_dict: dict, out_dir: str, threads: int = 1) -> list[str]:
    """Process-pool entry point: one schedule on `threads` CPU threads."""
    torch.set_num_threads(threads)
    return [str(p) for _, p in train_quant(QuantConfig.from_dict(cfg_dict), Path(out_dir))]


def save_quant_checkpoint(path: Path, model: QuantMLP, cfg: QuantConfig, parent_cfg: TrainConfig,
                          history: list[dict], seconds: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": 1,
        "kind": "quant",
        "arch": model.arch(),
        "state_dict": model.state_dict(),
        "config": cfg.to_dict(),
        "parent_config": parent_cfg.to_dict(),
        "history": list(history),
        "train_seconds": seconds,
        "versions": {"torch": str(torch.__version__), "stim": str(stim.__version__),
                     "python": platform.python_version()},
        "machine": platform.machine(),
    }, path)


def load_quant_checkpoint(path: str | Path) -> tuple[QuantMLP, dict]:
    """Returns (model in eval mode, the full checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = QuantMLP(**ckpt["arch"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def sparsity_of(model: QuantMLP) -> float:
    """Fraction of prunable (hidden-layer) float weights that are exactly zero."""
    ws = [layer.weight.detach().flatten() for layer in _prunable(model)]
    w = torch.cat(ws)
    return float((w == 0).float().mean())

