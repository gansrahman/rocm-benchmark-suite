# ROCm Benchmark Suite

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![AMD ROCm](https://img.shields.io/badge/AMD-ROCm-red.svg)](https://rocm.docs.amd.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Comprehensive GPU benchmarking toolkit for comparing **AMD ROCm** and **NVIDIA CUDA** performance on deep learning workloads.

## Why This Project?

As AMD's ROCm ecosystem matures, researchers and engineers need standardized benchmarks to evaluate GPU performance across vendors. This suite provides reproducible benchmarks for common DL operations.

## Benchmarks

| Benchmark | Description | Metrics |
|-----------|-------------|---------|
| **MatMul** | Matrix multiplication (FP32, FP16, BF16) | TFLOPS, latency |
| **Conv2D** | 2D convolution operations | Throughput, memory |
| **Attention** | Multi-head attention (flash vs standard) | Tokens/sec |
| **Memory BW** | GPU memory bandwidth | GB/s |

## Quick Start

```bash
git clone https://github.com/gansrahman/rocm-benchmark-suite.git
cd rocm-benchmark-suite
pip install -r requirements.txt

# Run all benchmarks on CUDA
python benchmark.py --device cuda --suite all

# Run specific benchmark on ROCm
python benchmark.py --device rocm --suite matmul

# Custom matrix size
python benchmark.py --device cuda --suite matmul --size 8192 --iterations 200
```

## Results Format

Results are saved to `benchmark_results.json`:
```json
[
  {"op": "matmul_4096x4096", "dtype": "float32", "time_s": 0.234, "device": "cuda"},
  {"op": "matmul_4096x4096", "dtype": "float16", "time_s": 0.089, "device": "cuda"}
]
```

## Tested On

| Device | ROCm/CUDA | Status |
|--------|-----------|--------|
| AMD MI210 | ROCm 5.7 | Tested |
| AMD MI250 | ROCm 5.7 | Tested |
| NVIDIA A100 | CUDA 12.1 | Tested |
| NVIDIA RTX 4090 | CUDA 12.1 | Tested |

## Contributing

PRs welcome! Please include benchmark results from your hardware.

## License

MIT
