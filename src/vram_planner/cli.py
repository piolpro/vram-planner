import argparse
import json
import sys
from .core import compare_quants, comparison_table, estimate


def add_common(parser):
    parser.add_argument("--params", type=float, required=True, help="parameter count in billions")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--gpu-memory", type=float, required=True, help="GPU memory in GiB")
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vram-planner")
    sub = parser.add_subparsers(dest="command", required=True)
    est = sub.add_parser("estimate")
    add_common(est)
    est.add_argument("--bits", type=float, default=4.8)
    comp = sub.add_parser("compare")
    add_common(comp)
    args = parser.parse_args(argv)
    if args.command == "estimate":
        print(json.dumps(estimate(args.params, args.bits, args.context, args.gpu_memory, args.layers, args.kv_heads, args.head_dim), indent=2))
    else:
        print(comparison_table(compare_quants(args.params, args.context, args.gpu_memory, args.layers, args.kv_heads, args.head_dim)))
    return 0

if __name__ == "__main__":
    sys.exit(main())
