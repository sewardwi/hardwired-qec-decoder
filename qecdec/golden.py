"""The golden model: the quantized NN decoder as integer arithmetic. This is the RTL spec.

Everything here is integer-only NumPy (int64). `qecdec.quant.QuantMLP.to_golden()` builds
it from a trained Brevitas model, and the two agree exactly; `tests/test_quant.py` and
`scripts/golden_check.py` check that, the latter on all 2^24 inputs at d = 3. The hardware
must compute exactly this:

    input        a[i] ∈ {0, 1}: detection event i, which is bit i of the input word
    each layer   acc[j] = bias[j] + Σ_i weight[j, i] · a[i]
                 Exact: the accumulator is wide enough that it never overflows (`acc_bits`
                 is the worst case over all inputs), so there is no wraparound and no
                 saturation inside a layer.
    hidden       a'[j] = clamp(acc[j] >> shift[j], 0, 2^act_bits − 1)
                 `>>` is an arithmetic right shift, i.e. floor(acc / 2^shift), rounding
                 toward −∞. The clamp at 0 is the ReLU (any negative accumulator shifts to a
                 negative number, so ReLU-then-shift and shift-then-clamp agree). The clamp
                 at the top saturates. If shift[j] < 0, it's acc << −shift[j] instead.
                 Each unit has its own constant shift (they're all equal unless the weights
                 were quantized with one scale per unit).
    output       flip = acc > 0 for the single output unit (0 means no flip). Equivalently,
                 flip is the inverted sign bit of acc − 1, so subtracting 1 from the output
                 bias makes it the inverted sign bit alone.

Weights are signed with a symmetric ("narrow") range: a b-bit weight lies in
±(2^(b−1) − 1). Activations are unsigned. The scales Brevitas trained with are powers of two
and are absorbed into the shifts; `acc_exp` keeps them only to convert an accumulator back
to the float logit (logit = acc · 2^−acc_exp), which the hardware never needs.

Cost proxy (for picking models before synthesis, Phase 3): Σ over layers of nonzero
weights × weight bits. Phase 4 replaces it with Yosys LUT counts.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT = "qecdec-golden-1"


def signed_bits(lo: int, hi: int) -> int:
    """Fewest two's-complement bits that hold every integer in [lo, hi]."""
    n = 1
    while not (-(1 << (n - 1)) <= lo and hi <= (1 << (n - 1)) - 1):
        n += 1
    return n


@dataclass
class GoldenLayer:
    weight: np.ndarray  # int64 [out, in]
    bias: np.ndarray  # int64 [out]
    weight_bits: int  # signed, narrow range: |weight| <= 2^(weight_bits-1) - 1
    in_bits: int  # unsigned width of this layer's inputs (1 for the detection events)
    shift: np.ndarray | None  # int64 [out]: requantization right shifts; None for the output
    act_bits: int | None  # width of this layer's output activations; None for the output
    acc_exp: np.ndarray | int = 0  # int64 [out]: unit j's accumulator scale is 2^-acc_exp[j]
    _range: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.weight = np.asarray(self.weight, dtype=np.int64)
        self.bias = np.asarray(self.bias, dtype=np.int64)
        self.acc_exp = np.broadcast_to(np.asarray(self.acc_exp, dtype=np.int64),
                                       self.bias.shape).copy()
        if self.shift is not None:
            self.shift = np.broadcast_to(np.asarray(self.shift, dtype=np.int64),
                                         self.bias.shape).copy()
        if self.weight.ndim != 2 or self.bias.shape != (self.weight.shape[0],):
            raise ValueError("weight must be [out, in] and bias [out]")
        limit = (1 << (self.weight_bits - 1)) - 1
        if np.abs(self.weight).max(initial=0) > limit:
            raise ValueError(f"weights outside the {self.weight_bits}-bit narrow range ±{limit}")
        if (self.shift is None) != (self.act_bits is None):
            raise ValueError("shift and act_bits are both set (hidden) or both None (output)")

    @property
    def is_output(self) -> bool:
        return self.shift is None

    @property
    def n_in(self) -> int:
        return self.weight.shape[1]

    @property
    def n_out(self) -> int:
        return self.weight.shape[0]

    def acc_range(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-unit (lowest, highest) accumulator value over every possible input."""
        if self._range is None:
            a_max = (1 << self.in_bits) - 1
            lo = self.bias + np.minimum(self.weight, 0).sum(1) * a_max
            hi = self.bias + np.maximum(self.weight, 0).sum(1) * a_max
            self._range = (lo, hi)
        return self._range

    @property
    def acc_bits(self) -> int:
        """Accumulator width (signed) that holds every unit's worst case."""
        lo, hi = self.acc_range()
        return signed_bits(int(lo.min()), int(hi.max()))

    @property
    def nonzero(self) -> int:
        return int(np.count_nonzero(self.weight))

    def accumulate(self, a: np.ndarray) -> np.ndarray:
        """acc = bias + a @ weight.T, int64 [N, out]."""
        return a @ self.weight.T + self.bias

    def requantize(self, acc: np.ndarray) -> np.ndarray:
        """Hidden layers: clamp(acc >> shift, 0, 2^act_bits - 1), unit by unit."""
        shifted = np.where(self.shift >= 0, acc >> np.maximum(self.shift, 0),
                           acc << np.maximum(-self.shift, 0))
        return np.clip(shifted, 0, (1 << self.act_bits) - 1)

    def to_dict(self) -> dict:
        lo, hi = self.acc_range()
        return {"weight": self.weight.tolist(), "bias": self.bias.tolist(),
                "weight_bits": self.weight_bits, "in_bits": self.in_bits,
                "shift": None if self.shift is None else self.shift.tolist(),
                "act_bits": self.act_bits, "acc_exp": self.acc_exp.tolist(),
                # Derived, for reading; from_dict recomputes and checks them.
                "acc_bits": self.acc_bits, "acc_min": int(lo.min()), "acc_max": int(hi.max()),
                "nonzero_weights": self.nonzero}

    @classmethod
    def from_dict(cls, d: dict) -> "GoldenLayer":
        layer = cls(weight=np.array(d["weight"], dtype=np.int64),
                    bias=np.array(d["bias"], dtype=np.int64), weight_bits=d["weight_bits"],
                    in_bits=d["in_bits"], shift=d["shift"], act_bits=d["act_bits"],
                    acc_exp=d.get("acc_exp", 0))
        if "acc_bits" in d and d["acc_bits"] != layer.acc_bits:
            raise ValueError("stored acc_bits doesn't match the weights")
        return layer


class GoldenModel:
    """The integer network: hidden layers, then one output unit."""

    def __init__(self, layers: list[GoldenLayer]):
        if not layers or not layers[-1].is_output or layers[-1].n_out != 1:
            raise ValueError("the last layer must be the single output unit")
        if any(layer.is_output for layer in layers[:-1]):
            raise ValueError("only the last layer can be the output")
        if layers[0].in_bits != 1:
            raise ValueError("the first layer's inputs are the 1-bit detection events")
        for prev, layer in zip(layers, layers[1:]):
            if layer.n_in != prev.n_out or layer.in_bits != prev.act_bits:
                raise ValueError("layer shapes or widths don't chain")
        self.layers = layers

    @property
    def n_inputs(self) -> int:
        return self.layers[0].n_in

    # --- Inference ----------------------------------------------------------------------

    def activations(self, dets: np.ndarray) -> list[np.ndarray]:
        """Every layer's output: each hidden layer's activations, then the output accumulator."""
        a = np.asarray(dets).astype(np.int64)
        if a.ndim != 2 or a.shape[1] != self.n_inputs or ((a != 0) & (a != 1)).any():
            raise ValueError(f"expected 0/1 inputs of shape [N, {self.n_inputs}]")
        return self._run(a)

    def _run(self, a: np.ndarray | None, first_acc: np.ndarray | None = None) -> list:
        """Layer by layer from inputs `a`, or from the first layer's accumulator if given."""
        outs = []
        for i, layer in enumerate(self.layers):
            acc = first_acc if i == 0 and first_acc is not None else layer.accumulate(a)
            if layer.is_output:
                outs.append(acc[:, 0])
            else:
                a = layer.requantize(acc)
                outs.append(a)
        return outs

    def forward(self, dets: np.ndarray) -> np.ndarray:
        """The output accumulator, int64 [N]. flip = forward(dets) > 0."""
        return self.activations(dets)[-1]

    def logits(self, dets: np.ndarray) -> np.ndarray:
        """The float logit the Brevitas model outputs: acc · 2^-acc_exp (exact in float64)."""
        return np.ldexp(self.forward(dets).astype(np.float64), -int(self.layers[-1].acc_exp[0]))

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        """`qecdec.baselines.Decoder`: bool [shots, n_det] -> predicted flip, bool [shots]."""
        dets = np.asarray(dets, dtype=bool)
        words = pack_words(dets)
        uniq, inverse = np.unique(words, return_inverse=True)
        return (self.forward(unpack_words(uniq, self.n_inputs)) > 0)[inverse.reshape(-1)]

    def truth_table(self, chunk: int = 2**20) -> np.ndarray:
        """flip for every possible input, bit-packed: uint8 [2^n / 8], little bit order.

        Bit v of the table (byte v >> 3, bit v & 7) is the flip for the input word v, whose
        bit i is detection event i. For speed the first layer is two lookups (low half and
        high half of the input bits), which gives the same integers as `forward`.
        """
        n = self.n_inputs
        if n > 26:
            raise ValueError(f"{n} inputs: too many to enumerate")
        first = self.layers[0]
        n_lo = n // 2
        lo_words = np.arange(1 << n_lo, dtype=np.int64)
        hi_words = np.arange(1 << (n - n_lo), dtype=np.int64)
        t_lo = unpack_words(lo_words, n_lo).astype(np.int64) @ first.weight[:, :n_lo].T
        t_hi = unpack_words(hi_words, n - n_lo).astype(np.int64) @ first.weight[:, n_lo:].T
        flips = np.empty(1 << n, dtype=bool)
        mask = (1 << n_lo) - 1
        for start in range(0, 1 << n, chunk):
            v = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
            acc = first.bias + t_lo[v & mask] + t_hi[v >> n_lo]
            flips[start:start + len(v)] = self._run(None, first_acc=acc)[-1] > 0
        return np.packbits(flips, bitorder="little")

    # --- Cost and serialization ---------------------------------------------------------

    def cost(self) -> dict:
        """Size measures: nonzero weights, the cost proxy (Σ nonzero × weight bits), and bit
        operations (Σ nonzero × weight bits × input bits), plus accumulator widths."""
        return {
            "nonzero_weights": sum(layer.nonzero for layer in self.layers),
            "weights": sum(layer.weight.size for layer in self.layers),
            "cost_proxy": sum(layer.nonzero * layer.weight_bits for layer in self.layers),
            "bops": sum(layer.nonzero * layer.weight_bits * layer.in_bits
                        for layer in self.layers),
            "acc_bits": [layer.acc_bits for layer in self.layers],
        }

    def to_dict(self) -> dict:
        return {"format": FORMAT, "n_inputs": self.n_inputs,
                "layers": [layer.to_dict() for layer in self.layers], "cost": self.cost()}

    @classmethod
    def from_dict(cls, d: dict) -> "GoldenModel":
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} model")
        return cls([GoldenLayer.from_dict(layer) for layer in d["layers"]])

    def save(self, path: str | Path, **metadata) -> None:
        Path(path).write_text(json.dumps({**self.to_dict(), **metadata}, indent=1) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "GoldenModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


def pack_words(dets: np.ndarray) -> np.ndarray:
    """bool [N, n] -> int64 [N] input words, bit i = column i (n <= 62)."""
    dets = np.asarray(dets, dtype=bool)
    if dets.shape[1] > 62:
        raise ValueError("too many inputs to pack into one int64 word")
    return dets.astype(np.int64) @ (np.int64(1) << np.arange(dets.shape[1], dtype=np.int64))


def unpack_words(words: np.ndarray, n: int) -> np.ndarray:
    """int64 [N] input words -> uint8 [N, n] of 0/1, column i = bit i."""
    words = np.asarray(words, dtype=np.int64)
    return ((words[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(np.uint8)
