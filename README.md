# vram-planner

Estimate local LLM VRAM requirements across quantizations, context lengths and hardware budgets.

![CI](https://github.com/piolpro/vram-planner/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

`vram-planner` gives quick evidence-based memory estimates before downloading a model. It separates weight memory, KV cache, activation overhead and available GPU headroom so tradeoffs are visible instead of hidden in a single yes/no answer.

## Features

- Weight memory estimates for arbitrary parameter counts and bit widths
- KV-cache estimates from layers, KV heads, head dimension and context length
- Quantization comparison tables
- Fits/does-not-fit output with headroom
- No machine-learning dependencies

## Install

```bash
pip install .
```

For development, clone the repository and run it directly:

```bash
python -m pip install -e .
```

## Quick start

```bash
vram-planner estimate --params 8 --bits 4.5 --context 32768 --gpu-memory 16
vram-planner compare --params 8 --context 32768 --gpu-memory 16
```

To plan for several concurrent sequences, pass `--batch` to either subcommand. Each sequence uses its own KV cache; model weights are counted once. Use `--runtime-overhead` for the additional runtime allocation in GiB. Defaults are one sequence and 1 GiB.

```bash
vram-planner compare --params 8 --gpu-memory 16 --context 32768 --batch 4 --runtime-overhead 1.5
```

These are estimates, not measured allocations. Supply the layer count, KV head count and head dimension of your model for a useful comparison.

## Test

```bash
python -m unittest discover -s tests -v
```

The core library uses only the Python standard library unless explicitly documented otherwise.

## License

MIT. See [LICENSE](LICENSE).
