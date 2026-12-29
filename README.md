# FlyMind

Tiny neural networks built from scratch in Python and with PyTorch. The project benchmarks these models against GPT, Gemini, and GitHub Copilot on simple regression and classification tasks.

## Models

| File | Model | Hidden Neurons | Parameters | Library | Task | Loss |
|------|-------|----------------|------------|---------|------|------|
| `FlyMind-0_0_1_mewol.py` | Mewol | 1 | 2 | manual | y = 2x | MSE 0.638 |
| `FlyMind-0_0_1_veloin.py` | Veloin | 2 | 7 | manual | y = 2x | MSE 1e-33 |
| `FlyMind-0_0_1_hydro.py` | Hydro | 3–10 | ~21 | gradwave | y = 2x | MSE 0.0 |
| `FlyMind-0_0_2_smart.py` | Smart | 15 | 46 | PyTorch (GPU) | y = x² | MSE 0.134 |
| `FlyMind-0_0_2_medium.py` | Medium | 50 | 151 | PyTorch (GPU) | y = x² | MSE 0.0016 |
| `FlyMind-0_0_2_neon.py` | Neon | 500 | 1501 | PyTorch (GPU) | y = x² | MSE 0.57 |
| `FlyMind-0_0_2_neon_max.py` | Neon Max | 1000 | 3001 | PyTorch (GPU) | y = x² | MSE 2.05 |
| `FlyMind-0_0_3_small.py` | Small | 3333 | 10000 | PyTorch (GPU) | y = x² | MSE 0.186 |
| `FlyMind-0_0_3_big_mini.py` | Big Mini | 100 | 301 | PyTorch (GPU) | XOR | BCE 0.000012 |
| `FlyMind-0_0_3_big_plus.py` | Big+ | 6666 | 20000 | PyTorch (GPU) | XOR | BCE 0.000000 |
| `FlyMind-0_0_4_multi.py` | Multi | 7777 | 23332 | PyTorch (GPU) | x1 * x2 | MSE 0.0018 |

## Dependencies

| Model | Python | Libraries | GPU |
|-------|--------|-----------|-----|
| Mewol | 3.8+ | none | no |
| Veloin | 3.8+ | none | no |
| Hydro | 3.8+ | `gradwave` | no |
| Smart | 3.10+ | `torch` | CUDA (optional) |
| Medium | 3.10+ | `torch` | CUDA (optional) |
| Neon | 3.10+ | `torch` | CUDA (optional) |
| Neon Max | 3.10+ | `torch` | CUDA (optional) |
| Small | 3.10+ | `torch` | CUDA (optional) |
| Big Mini | 3.10+ | `torch` | CUDA (optional) |
| Big+ | 3.10+ | `torch` | CUDA (optional) |
| Multi | 3.10+ | `torch` | CUDA (optional) |

### Installation

**Mewol, Veloin:**
```bash
python FlyMind-0_0_1_mewol.py
python FlyMind-0_0_1_veloin.py
