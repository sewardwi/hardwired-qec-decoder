"""Generate the hardwired Verilog for a golden model (Phase 4 Track B; see qecdec/rtl.py).

    uv run hw/gen_rtl.py              # the chosen model -> hw/rtl/qec_decoder.v (+ .json)
    uv run hw/gen_rtl.py --golden results/si1000-cz-var/quant/models/NAME.json \\
        --out-dir runs/rtl/NAME [--split 8]

The .json next to the Verilog records the latency, the stages, and each layer's live units,
addends and widths. scripts/rtl_check.py verifies the result against the golden model.
"""

import argparse
from pathlib import Path

from qecdec.rtl import REPO, generate_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--golden", type=Path,
                    default=REPO / "results" / "si1000-cz-var" / "golden" / "weights.json",
                    help="golden-model JSON (default: the chosen model's weights.json)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "hw" / "rtl")
    ap.add_argument("--split", type=int, default=0,
                    help="register partial sums of up to this many addends (an extra stage "
                         "for each layer with longer sums); 0 = off")
    args = ap.parse_args()
    design = generate_file(args.golden, args.out_dir, split=args.split)
    info = design.info
    print(f"{args.out_dir / 'qec_decoder.v'}: {info['model']}, latency {info['latency']} "
          f"cycles ({', '.join(info['stages'])})")
    for layer in info["layers"]:
        print(f"  layer {layer['layer']}: {layer['live_units']}/{layer['units']} live units, "
              f"{layer['terms']} addends (up to {layer['max_terms']} per unit), accumulators "
              f"{min(layer['acc_bits'])}-{max(layer['acc_bits'])} bits")


if __name__ == "__main__":
    main()
