"""Phase 4 Track B: generate "hardwired" Verilog from a golden model (`qecdec.golden`).

The weights become constants in the logic. There's no weight memory and no multiplier: each
unit's accumulator is one sum of terms, where a 1-bit input contributes `x ? w : 0` and a
multi-bit activation a contributes w·a as shifted copies of a (w in canonical signed-digit
form, e.g. 7·a = (a << 3) − a). The arithmetic is exactly the golden model's:

    acc   = bias + Σ w·a           exact; every unit's accumulator is wide enough for its range
    a'    = clamp(acc >> shift, 0, 2^act_bits − 1)   arithmetic shift (floor); left if negative
    flip  = acc > 0, computed as the inverted sign bit of acc − 1 (the − 1 is in the bias)

What the generator does beyond transcribing the weights, all of it exact:
  - Interval analysis gives each unit's accumulator range from the ranges of its inputs, so
    each accumulator is only as wide as that unit needs (`golden` sizes them per layer).
  - Sums are computed modulo 2^width in unsigned arithmetic. Two's complement makes that
    exact, since the true result fits in the width.
  - Units whose activation is a constant (fully pruned rows, or a range that clamps to one
    value) are folded into the next layer's biases. Units nothing downstream uses are left
    out. Activations are stored in as few bits as their range needs.
  - The requantizer only has a ReLU or a saturation branch where the range can reach it.

Pipeline: a register on the input, one after each layer (the activations), and the output
flip, so the latency is 2 + the number of hidden layers cycles at II = 1. A valid bit runs
alongside the data; `rst` (synchronous) clears only the valid bits. With `split = K`, a
layer whose units have more than K terms gets an extra stage: K-term partial sums are
registered, then added.

`scripts/rtl_check.py` verifies the output exhaustively against the golden truth table.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from qecdec.golden import GoldenModel, signed_bits

MODULE = "qec_decoder"
REPO = Path(__file__).resolve().parent.parent
GENERATOR = "qecdec.rtl (hw/gen_rtl.py)"


def floor_shift(v: int, s: int) -> int:
    """v >> s, floor (arithmetic); a left shift if s < 0. Same as `GoldenLayer.requantize`."""
    return v >> s if s >= 0 else v << -s


def csd(w: int) -> list[tuple[int, int]]:
    """Canonical signed digits (non-adjacent form) of w: (k, ±1) pairs with w = Σ ±2^k.

    It has the fewest nonzero digits of any signed-digit form, i.e. the fewest adder terms.
    """
    digits, k = [], 0
    while w:
        if w & 1:
            d = 2 - (w & 3)  # +1 if w ≡ 1 (mod 4), −1 if w ≡ 3 (mod 4)
            digits.append((k, d))
            w -= d
        w >>= 1
        k += 1
    return digits


@dataclass(eq=False)
class Signal:
    """A live value feeding the next layer: a detection-event bit or a hidden activation."""
    name: str
    width: int
    lo: int  # range over every possible input
    hi: int


@dataclass
class Term:
    src: Signal
    coef: int  # signed weight


@dataclass
class Unit:
    """One neuron after constant folding."""
    layer: int  # 1-based
    index: int
    bias: int  # including folded constants (and the − 1 for the output unit)
    terms: list[Term]
    lo: int  # accumulator range (for the output unit: of acc − 1)
    hi: int
    shift: int | None = None  # hidden units only
    act_bits: int | None = None
    out: Signal | None = None  # the activation; None if constant or the output unit
    const: int | None = None  # the activation if it's constant (folded into the next layer)
    live: bool = False

    @property
    def width(self) -> int:
        return signed_bits(self.lo, self.hi)

    @property
    def is_output(self) -> bool:
        return self.shift is None


@dataclass
class Plan:
    n_inputs: int
    layers: list[list[Unit]]
    inputs: list[Signal]
    used_inputs: list[int] = field(default_factory=list)


def plan(golden: GoldenModel) -> Plan:
    """Fold constants, find each unit's range, and mark the live units."""
    inputs = [Signal(f"x[{i}]", 1, 0, 1) for i in range(golden.n_inputs)]
    srcs: list[Signal | int] = list(inputs)
    layers = []
    for li, layer in enumerate(golden.layers, start=1):
        units = []
        for j in range(layer.n_out):
            bias, terms = int(layer.bias[j]), []
            for i in range(layer.n_in):
                w = int(layer.weight[j, i])
                if w == 0:
                    continue
                if isinstance(srcs[i], int):  # a constant activation: fold it into the bias
                    bias += w * srcs[i]
                else:
                    terms.append(Term(srcs[i], w))
            lo = bias + sum(min(t.coef * t.src.lo, t.coef * t.src.hi) for t in terms)
            hi = bias + sum(max(t.coef * t.src.lo, t.coef * t.src.hi) for t in terms)
            if layer.is_output:
                units.append(Unit(li, j, bias - 1, terms, lo - 1, hi - 1))
                continue
            s, a_max = int(layer.shift[j]), (1 << layer.act_bits) - 1
            a_lo = min(max(floor_shift(lo, s), 0), a_max)
            a_hi = min(max(floor_shift(hi, s), 0), a_max)
            unit = Unit(li, j, bias, terms, lo, hi, shift=s, act_bits=layer.act_bits)
            if a_lo == a_hi:
                unit.const = a_lo
            else:
                unit.out = Signal(f"h{li}_{j}", a_hi.bit_length(), a_lo, a_hi)
            units.append(unit)
        layers.append(units)
        srcs = [u.const if u.const is not None else u.out for u in units]

    # Liveness, from the output back: a unit is live if a live unit downstream uses it.
    layers[-1][0].live = True
    for li in range(len(layers) - 1, 0, -1):
        used = {id(t.src) for u in layers[li] if u.live for t in u.terms}
        for u in layers[li - 1]:
            u.live = u.out is not None and id(u.out) in used
    used = {id(t.src) for u in layers[0] if u.live for t in u.terms}
    used_inputs = [i for i, s in enumerate(inputs) if id(s) in used]
    return Plan(golden.n_inputs, layers, inputs, used_inputs)


# --- Verilog text ------------------------------------------------------------------------

def _const(width: int, value: int) -> str:
    return f"{width}'d{value}"


def _shifted(src: Signal, k: int, width: int) -> str | None:
    """(src << k) as a `width`-bit vector, truncated to the width (exact mod 2^width)."""
    if k >= width:
        return None
    keep = min(src.width, width - k)  # source bits that land inside the width
    sig = src.name if keep == src.width else (
        f"{src.name}[{keep - 1}]" if keep == 1 else f"{src.name}[{keep - 1}:0]")
    parts = []
    if width - k - keep:
        parts.append(f"{width - k - keep}'b0")
    parts.append(sig)
    if k:
        parts.append(f"{k}'b0")
    return parts[0] if len(parts) == 1 else "{" + ", ".join(parts) + "}"


@dataclass
class Item:
    """One addend of a unit's sum: sign · (constant, or a 1-bit input switching a constant,
    or an activation shifted left by k)."""
    sign: int
    src: Signal | None  # None: a constant
    mag: int = 0  # the constant (constant items and 1-bit sources)
    k: int = 0  # the shift (multi-bit sources)

    @property
    def max(self) -> int:
        return self.mag if self.src is None or self.src.width == 1 else self.src.hi << self.k

    def expr(self, width: int) -> str | None:
        """This addend's magnitude as a `width`-bit vector (truncated mod 2^width)."""
        if self.src is None:
            m = self.mag % (1 << width)
            return _const(width, m) if m else None
        if self.src.width == 1:
            m = self.mag % (1 << width)
            return f"({self.src.name} ? {_const(width, m)} : {_const(width, 0)})" if m else None
        return _shifted(self.src, self.k, width)


def _items(unit: Unit) -> list[Item]:
    """The unit's sum, bias included, as signed addends."""
    items = [Item(1 if unit.bias > 0 else -1, None, mag=abs(unit.bias))] if unit.bias else []
    for t in unit.terms:
        if t.src.width == 1:  # x ? |w| : 0
            items.append(Item(1 if t.coef > 0 else -1, t.src, mag=abs(t.coef)))
        else:  # w·a = Σ ±(a << k); the digits of a negative weight are negative
            items += [Item(d, t.src, k=k) for k, d in csd(t.coef)]
    return items


def _group_width(items: list[Item]) -> int:
    """Width that holds the sum of these (same-sign) addends' magnitudes."""
    return max(1, sum(it.max for it in items).bit_length())


def _sum(exprs: list[str], width: int, indent: str, per_line: int = 4) -> str:
    """exprs joined with +, `per_line` to a line."""
    if not exprs:
        return _const(width, 0)
    out = []
    for n, e in enumerate(exprs):
        out.append(e if n == 0 else (f"\n{indent}+ {e}" if n % per_line == 0 else f" + {e}"))
    return "".join(out)


def _fit(name: str, src_width: int, width: int) -> str:
    """An unsigned `src_width`-bit signal as `width` bits: zero-extended or truncated."""
    if src_width == width:
        return name
    if src_width < width:
        return f"{{{width - src_width}'b0, {name}}}"
    return f"{name}[{width - 1}:0]" if width > 1 else f"{name}[0]"


def _bits(name: str, positions: list[int | None]) -> str:
    """Concatenate bits of `name` (MSB first); None is a constant 0. Runs become slices."""
    parts, i = [], 0
    while i < len(positions):
        p = positions[i]
        j = i
        if p is None:
            while j + 1 < len(positions) and positions[j + 1] is None:
                j += 1
            parts.append(f"{j - i + 1}'b0")
        else:
            while j + 1 < len(positions) and positions[j + 1] == positions[j] - 1:
                j += 1
            hi, lo = p, positions[j]
            parts.append(f"{name}[{hi}]" if hi == lo else f"{name}[{hi}:{lo}]")
        i = j + 1
    return parts[0] if len(parts) == 1 else "{" + ", ".join(parts) + "}"


def requant_expr(unit: Unit, acc: str) -> str:
    """clamp(acc >> shift, 0, 2^act_bits − 1) for this unit's range, as Verilog."""
    w, s, out = unit.width, unit.shift, unit.out
    a_max = (1 << unit.act_bits) - 1
    # For acc >= 0, bit p of (acc >> s) is bit p + s of acc (0 below bit 0).
    data = _bits(acc, [p + s if p + s >= 0 else None for p in range(out.width - 1, -1, -1)])
    expr = data
    saturates = floor_shift(unit.hi, s) > a_max
    if saturates:  # reachable: acc >= 2^(act_bits + s) gives the maximum
        lo_bit = max(unit.act_bits + s, 0)
        cond = f"{acc}[{w - 2}]" if lo_bit == w - 2 else f"|{acc}[{w - 2}:{lo_bit}]"
        expr = f"{cond} ? {_const(out.width, a_max)} : {data}"
    if unit.lo < 0:  # the ReLU is reachable: a negative accumulator gives 0
        expr = f"{acc}[{w - 1}] ? {_const(out.width, 0)} : " + (f"({expr})" if saturates
                                                                 else expr)
    return expr


@dataclass
class Design:
    verilog: str
    info: dict


def generate(golden: GoldenModel, *, split: int = 0, model: str = "",
             source: str = "", source_sha256: str = "") -> Design:
    """The Verilog module and a summary (latency, widths, term counts)."""
    p = plan(golden)
    n = p.n_inputs
    stage_names = ["input"]
    layer_info = []
    body = []

    def emit(line=""):
        body.append(line)

    # Stage 0: the input register.
    unused = [i for i in range(n) if i not in p.used_inputs]
    emit("    // Stage 0: register the inputs.")
    if unused:
        emit(f"    // Detection events {', '.join(map(str, unused))} have no remaining weights, "
             "so their bits of x are unused.")
        emit("    /* verilator lint_off UNUSEDSIGNAL */")
    emit("    reg [N_DET-1:0] x;")
    if unused:
        emit("    /* verilator lint_on UNUSEDSIGNAL */")
    emit("    always @(posedge clk) x <= in_dets;")
    emit()

    for li, units in enumerate(p.layers, start=1):
        live = [u for u in units if u.live]
        is_out = units[0].is_output
        n_in = len({id(t.src) for u in live for t in u.terms})
        widths = {u.index: u.width for u in live}
        items = {u.index: _items(u) for u in live}
        max_terms = max((len(v) for v in items.values()), default=0)
        do_split = bool(split) and max_terms > split
        title = "output" if is_out else f"hidden layer {li}"
        emit(f"    // Layer {li} ({title}): {len(live)} live units"
             + (f" of {len(units)}" if len(live) != len(units) else "")
             + f", {n_in} live inputs, up to {max_terms} addends per unit"
             + (f"; partial sums of up to {split} addends are registered first (one extra "
                "stage)" if do_split else "") + ".")
        emit("    // Each accumulator is (sum of positive addends) - (sum of negative addends), "
             "each sum")
        emit("    // only as wide as its own maximum. The requantizer drops low accumulator "
             "bits, and")
        emit("    // the output stage reads only the sign, so not every bit is read.")
        emit("    /* verilator lint_off UNUSEDSIGNAL */")
        accs, reg_lines = [], []  # accs: (unit index, name, width, expression)
        for u in live:
            w = widths[u.index]
            groups = []  # (sign, signal name, width)
            for sign, tag in ((1, "p"), (-1, "n")):
                same = [it for it in items[u.index] if it.sign == sign]
                chunks = [same[k:k + split] for k in range(0, len(same), split)] \
                    if do_split else ([same] if same else [])
                for c, chunk in enumerate(chunks):
                    gw = _group_width(chunk)
                    nm = f"l{li}_{tag}{u.index}" + (f"_{c}" if len(chunks) > 1 else "")
                    exprs = [e for e in (it.expr(gw) for it in chunk) if e is not None]
                    emit(f"    wire [{gw - 1}:0] {nm} = {_sum(exprs, gw, ' ' * 8)};")
                    if do_split:
                        emit(f"    reg  [{gw - 1}:0] {nm}_q;")
                        reg_lines.append(f"        {nm}_q <= {nm};")
                        nm += "_q"
                    groups.append((sign, nm, gw))
            parts = []
            for sign, nm, gw in groups:
                op = ("- " if sign < 0 else "") if not parts else (" - " if sign < 0 else " + ")
                parts.append(op + _fit(nm, gw, w))
            accs.append((u.index, f"l{li}_acc{u.index}", w, "".join(parts) or _const(w, 0)))
            if not do_split:
                emit(f"    wire [{w - 1}:0] {accs[-1][1]} = {accs[-1][3]};")
        if do_split:
            emit("    always @(posedge clk) begin")
            body.extend(reg_lines)
            emit("    end")
            stage_names.append(f"layer {li} partial sums")
            for _, nm, w, expr in accs:
                emit(f"    wire [{w - 1}:0] {nm} = {expr};")
        acc_names = {j: nm for j, nm, _, _ in accs}
        emit("    /* verilator lint_on UNUSEDSIGNAL */")
        if is_out:
            u = live[0]
            emit("    // flip = acc > 0, i.e. acc - 1 >= 0: the bias already includes the - 1.")
            emit("    reg flip_q;")
            emit(f"    always @(posedge clk) flip_q <= ~{acc_names[u.index]}[{u.width - 1}];")
            stage_names.append("output")
        else:
            for u in live:
                emit(f"    reg [{u.out.width - 1}:0] {u.out.name};")
            emit("    always @(posedge clk) begin")
            for u in live:
                emit(f"        {u.out.name} <= {requant_expr(u, acc_names[u.index])};")
            emit("    end")
            stage_names.append(f"layer {li}")
        emit()
        layer_info.append({
            "layer": li, "units": len(units), "live_units": len(live),
            "constant_units": sum(u.const is not None for u in units),
            "live_inputs": n_in, "terms": sum(len(v) for v in items.values()),
            "max_terms": max_terms, "acc_bits": [widths[u.index] for u in live],
            "act_bits": None if is_out else [u.out.width for u in live],
            "shifts": None if is_out else sorted({u.shift for u in live}),
            "stages": 2 if do_split else 1,
        })

    latency = len(stage_names)
    head = [
        f"// {MODULE}: hardwired NN decoder for the d=3 surface code ({n} detection events in,",
        "// one \"logical flip\" bit out). Generated by " + GENERATOR + "; don't edit by hand.",
        f"// Model: {model or 'unnamed'}" + (f", from {source}" if source else ""),
    ]
    if source_sha256:
        head.append(f"// Source sha256: {source_sha256}")
    head += [
        "//",
        "// The arithmetic is the golden model's (qecdec/golden.py), bit for bit: per unit,",
        "// acc = bias + sum(w * a) exactly, then a' = clamp(acc >>> shift, 0, 2^bits - 1);",
        "// the output is acc > 0. No multipliers: 1-bit inputs switch constants in or out,",
        "// and w * a is a sum of shifted copies of a (canonical signed digits). Accumulators",
        "// are unsigned sums modulo 2^width, which is exact because each unit's width holds",
        "// its whole range.",
        "//",
        f"// Latency: {latency} cycles, II = 1: an input presented in clock cycle c (sampled",
        f"// at the edge that ends it) appears on out_valid/out_flip in cycle c + {latency}.",
        f"// Stages: {', '.join(stage_names)}.",
        "// rst is synchronous and clears only the valid bits; out_flip is meaningful only",
        "// while out_valid is high.",
        "",
        "`default_nettype none",
        "",
        f"module {MODULE} (",
        "    input  wire        clk,",
        "    input  wire        rst,",
        "    input  wire        in_valid,",
        f"    input  wire [{n - 1}:0] in_dets,  // bit i = detection event i",
        "    output wire        out_valid,",
        "    output wire        out_flip",
        ");",
        f"    localparam integer N_DET = {n};",
        f"    localparam integer LATENCY = {latency};",
        "",
        "    // The valid bit travels alongside the data, one register per stage.",
        "    reg [LATENCY-1:0] valid;",
        "    always @(posedge clk)",
        "        if (rst) valid <= {LATENCY{1'b0}};",
        "        else     valid <= {valid[LATENCY-2:0], in_valid};",
        "    assign out_valid = valid[LATENCY-1];",
        "",
    ]
    tail = ["    assign out_flip = flip_q;", "", "endmodule", "", "`default_nettype wire", ""]
    verilog = "\n".join(head + body + tail)
    info = {
        "module": MODULE, "generator": GENERATOR, "model": model, "source": source,
        "source_sha256": source_sha256, "n_inputs": n, "used_inputs": p.used_inputs,
        "latency": latency, "stages": stage_names, "split": split, "layers": layer_info,
    }
    return Design(verilog, info)


def generate_file(golden_path: str | Path, out_dir: str | Path, *, split: int = 0,
                  name: str = MODULE) -> Design:
    """Generate from a golden-model JSON; writes <name>.v and <name>.json to out_dir."""
    golden_path = Path(golden_path)
    raw = golden_path.read_bytes()
    meta = json.loads(raw)
    try:  # recorded relative to the repo, so the output doesn't depend on the working dir
        source = golden_path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        source = golden_path.as_posix()
    design = generate(GoldenModel.from_dict(meta), split=split, model=meta.get("model", ""),
                      source=source, source_sha256=hashlib.sha256(raw).hexdigest())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.v").write_text(design.verilog)
    (out_dir / f"{name}.json").write_text(json.dumps(design.info, indent=1) + "\n")
    return design
