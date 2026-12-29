# NestedLoRA

Practical continual learning for local LLMs inspired by **Nested Learning** and biological **Complementary Learning Systems**.

Instead of naive online fine-tuning (which causes catastrophic forgetting), `NestedLoRA` freezes the base model and orchestrates two LoRA adapters operating at different frequencies:

- **Salience Scorer:** Filters trivial chatter, duplicates, and prompt-injection patterns before fast updates, optionally modulated by model surprise (response cross-entropy loss).
- **Fast LoRA (Hippocampus):** Rapidly absorbs new daily facts and user interactions on top of frozen Slow LoRA weights.
- **Slow LoRA (Neocortex):** Consolidates verified knowledge during offline `sleep_consolidate()` cycles using a persistent **Replay Buffer** (Reservoir Sampling) and **KL-Divergence regularization** anchored to the frozen base model (zero extra VRAM, default `kl_weight=0.05`).
- **Regression Gate:** Automatically evaluates core reasoning/knowledge after every update using prompt-aligned word-boundary matching and rolls back weights if degradation exceeds your threshold.

## Quickstart

```bash
pip install -r requirements.txt
# Optional 4-bit QLoRA support on CUDA GPUs:
pip install -e ".[qlora]"

python examples/demo.py
```

Enable 4-bit QLoRA on a CUDA GPU via `NestedLoRAConfig`:

```python
config = NestedLoRAConfig(
    base_model_name="Qwen/Qwen2.5-3B-Instruct",
    load_in_4bit=True,
    gradient_checkpointing=True,
)
```

## Running Tests

```bash
pip install pytest
pytest -v
```

## Benchmarks (`Qwen/Qwen2.5-0.5B-Instruct`, Kaggle CPU `float32`)

### MVP (`f023f20`) vs Persistence + Training Fixes (`c453732`, PR #1)

| Metric | MVP (`f023f20`) | Fixed (`c453732`) |
|---|---:|---:|
| Unit tests (`pytest -v`) | 5 passed | **11 passed** |
| Day 1 `learn_fast` recall | 0/4 (0%) | **4/4 (100%)** |
| Day 1 `sleep_consolidate` recall | 0/4 (0%) | **3/4 (75%)** |
| Day 2 `sleep_consolidate` (D1 \| D2) | 0/4 \| 0/4 | **3/4 \| 4/4** |
| Core reasoning (`core_tests`) | 6/6 (with drift/EOS issues) | **6/6 (clean EOS)** |
| `pending_experiences` across restart | `1 → 0` (lost) | **`1 → 1` (preserved)** |
| `ReplayBuffer.seen_count` reload | `25 → 5` (broken) | **`25 → 25` (fixed)** |
| Rollback stress (`lr=2e-3`, poison) | Core restored | **Core + D1 + D2 restored** |

### KL-Divergence Regularization Sweep (`sleep_consolidate`, `kl_reference="base"`)

| `kl_weight` | `core` | `D1` | `D2` | `avg_kl_d1` | `avg_kl_d2` |
|---:|---:|---:|---:|---:|---:|
| `0.00` (`none`) | 1.00 | 0.75 | 1.00 | 5.10 | 4.63 |
| `0.02` | 1.00 | 0.75 | 0.75 | 2.70 | 2.45 |
| `0.03` | 1.00 | 0.75 | 0.75 | 2.72 | 2.48 |
| **`0.05` (default)** | **1.00** | **0.75** | **0.75** | **1.97** | **1.79** |
| `0.10` | 1.00 | 0.50 | 0.75 | 1.67 | 1.44 |

### GPU Benchmark (`Qwen/Qwen2.5-1.5B-Instruct`, Kaggle Tesla T4 `sm_75`)

Environment: `torch 2.11.0+cu130`, `transformers 5.20.2`, `peft 0.21.2`, `bitsandbytes 0.51.0` (`19/19` tests passed; `_resolve_dtype("cuda")` auto-selected `float16`).

| Mode | `init_sec` | Mem After Init | Peak VRAM | `d1_fast` | `d1_sleep` | `d2_sleep` (`D1` / `D2`) | `final_core` | Rollback Stress | `svd_diag` |
|---|---:|---:|---:|---|---|---|---|---|---|
| **FP16** (`load_in_4bit=False`) | 27.62s | 3124.1 MB | 3570.7 MB | `rolled_back` (`gate=0.9`) | `skipped` | `0.25` / `0.50` (`kl=0.875`) | **1.00** | `0.0 → 1.0` | `ok` |
| **4-bit QLoRA** (`NF4`, `gc=True`) | 5.24s | **1665.4 MB** | **2105.9 MB (−41%)** | `approved` (**4/4 recall**) | `consolidated` (`0.25`, `kl=0.660`) | `0.50` / `0.50` (`kl=1.548`) | **1.00** | `0.0 → 1.0` | `ok` |

## Roadmap

- [x] 4-bit QLoRA support via `bitsandbytes`
- [x] KL-Divergence regularization during `sleep_consolidate`
- [x] Salience scorer to filter noisy interactions before fast updates
