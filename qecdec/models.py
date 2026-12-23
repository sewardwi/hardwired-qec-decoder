"""NN decoder models (Phase 2: float; Phase 3 adds the Brevitas-quantized versions).

`MLP` maps detection events (0/1 floats) to one logit for "the observable flipped".
`NNDecoder` runs a trained model behind the project's `Decoder` interface, so it goes
through the same evaluation code as PyMatching. In hardware only the sign of the logit
matters, so the decoder predicts a flip where the logit is positive.
"""

from pathlib import Path

import numpy as np
import stim
import torch
from torch import nn

from qecdec.baselines import syndrome_index


class MLP(nn.Module):
    """`depth` hidden layers of `width` ReLU units, then one output logit."""

    def __init__(self, n_inputs: int, width: int, depth: int):
        super().__init__()
        if depth < 1 or width < 1:
            raise ValueError("width and depth must be at least 1")
        self.n_inputs, self.width, self.depth = n_inputs, width, depth
        layers: list[nn.Module] = []
        fan_in = n_inputs
        for _ in range(depth):
            layers += [nn.Linear(fan_in, width), nn.ReLU()]
            fan_in = width
        layers.append(nn.Linear(fan_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """float [batch, n_inputs] -> logits [batch]."""
        return self.net(x).squeeze(-1)

    def arch(self) -> dict:
        """Constructor arguments, for checkpoints."""
        return {"n_inputs": self.n_inputs, "width": self.width, "depth": self.depth}


def param_count(model: nn.Module) -> int:
    """Number of weights and biases."""
    return sum(p.numel() for p in model.parameters())


class NNDecoder:
    """Runs a trained model as a `qecdec.baselines.Decoder`: flip where the logit > 0.

    Shots often repeat the same input (at p = 0.1%, 84% of d=3 shots have no detection
    events at all), so the model runs once per distinct input in the batch.
    """

    def __init__(self, model: nn.Module, *, batch: int = 2**16):
        self.model = model.eval()
        self.batch = batch

    def logits(self, dets: np.ndarray) -> np.ndarray:
        """Raw logits, float [shots]; no deduplication."""
        out = []
        with torch.no_grad():
            for i in range(0, len(dets), self.batch):
                x = torch.from_numpy(np.asarray(dets[i:i + self.batch], dtype=np.float32))
                out.append(self.model(x).numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        dets = np.asarray(dets, dtype=bool)
        if dets.shape[1] <= 32:
            _, first, inverse = np.unique(syndrome_index(dets), return_index=True,
                                          return_inverse=True)
        else:
            packed = np.packbits(dets, axis=1, bitorder="little")
            _, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
        return (self.logits(dets[first]) > 0)[inverse.reshape(-1)]


class CheckpointDecoderFactory:
    """A picklable `DecoderFactory` that loads an NN decoder from a checkpoint file.

    Use it where a factory has to cross process boundaries (Sinter workers). The model must
    have been trained for the DEM's number of detectors.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)

    def __call__(self, dem: stim.DetectorErrorModel) -> NNDecoder:
        from qecdec.train import load_checkpoint  # avoids a circular import

        model, _ = load_checkpoint(self.path)
        if model.n_inputs != dem.num_detectors:
            raise ValueError(f"{self.path}: model takes {model.n_inputs} inputs, but the DEM "
                             f"has {dem.num_detectors} detectors")
        return NNDecoder(model)
