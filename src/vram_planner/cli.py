import argparse
import json
import math
import sys
from .core import compare_quants, comparison_table, estimate


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return parsed


def nonnegative_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return parsed


def add_common(parser):
    parser.add_argument("--params", type=positive_float, required=True, help="parameter count in billions")
    parser.add_argument("--context", type=positive_int, default=8192)
    parser.add_argument("--gpu-memory", type=positive_float, required=True, help="GPU memory in GiB")
    parser.add_argument("--layers", type=positive_int, default=32)
    parser.add_argument("--kv-heads", type=positive_int, default=8)
    parser.add_argument("--head-dim", type=positive_int, default=128)
    parser.add_argument("--batch", type=positive_int, default=1, help="number of concurrent sequences")
    parser.add_argument("--runtime-overhead", type=nonnegative_float, default=1.0,
                        help="additional runtime allocation in GiB (default: 1)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vram-planner")
    sub = parser.add_subparsers(dest="command", required=True)
    est = sub.add_parser("estimate")
    add_common(est)
    est.add_argument("--bits", type=positive_float, default=4.8)
    comp = sub.add_parser("compare")
    add_common(comp)
    args = parser.parse_args(argv)
    options = dict(layers=args.layers, kv_heads=args.kv_heads, head_dim=args.head_dim,
                   batch=args.batch, runtime_overhead_gib=args.runtime_overhead)
    if args.command == "estimate":
        print(json.dumps(estimate(args.params, args.bits, args.context, args.gpu_memory, **options), indent=2))
    else:
        print(comparison_table(compare_quants(args.params, args.context, args.gpu_memory, **options)))
    return 0

if __name__ == "__main__":
    sys.exit(main())
