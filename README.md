# NestedLoRA

Practical continual learning for local LLMs inspired by **Nested Learning** and biological **Complementary Learning Systems**.

Instead of naive online fine-tuning (which causes catastrophic forgetting), `NestedLoRA` freezes the base model and orchestrates two LoRA adapters operating at different frequencies:

- **Salience Scorer:** Filters trivial chatter, duplicates, and prompt-injection patterns before fast updates, optionally modulated by model surprise (response cross-entropy loss).
- **Fast LoRA (Hippocampus):** Rapidly absorbs new daily facts and user interactions on top of frozen Slow LoRA weights.
- **Slow LoRA (Neocortex):** Consolidates verified knowledge during offline `sleep_consolidate()` cycles using **Attention+MLP** LoRA adapters, a persistent **Replay Buffer** (Reservoir Sampling, `replay_ratio=0.5`, `min_replay_samples=2`), cosine LR scheduling, per-epoch shuffling, and **KL-Divergence regularization** anchored to the frozen base model (zero extra VRAM, default `kl_weight=0.05`, `kl_apply_to="replay_only"`).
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

> **Note:** Default `target_modules` targets both attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), matching Qwen, Llama, Mistral, and Gemma architectures. Override `target_modules` for other model families.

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

### v0.3 Consolidation Ablation (`sleep_consolidate`, `Qwen/Qwen2.5-0.5B-Instruct`, `kl_weight=0.05`)

Controlled ablation with fixed seed (`42`), `replay_used=2` on Day 2 (`math.ceil` rounding), and 10 `core_tests` (`Shakespeare` and `7` were missed identically by all 6 variants on `0.5B`):

| Variant | `d1_s1` | `d1_final` | `d2_final` | `core` | `r1_loss` | `r2_kl` | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_v02_baseline` (ep=6, const LR, no shuffle, `kl=all`) | 0.75 | 0.50 | 1.00 | 0.80 | 0.897 | 1.32 | 214.5s |
| `B_v03_defaults` (ep=8, cosine, shuffle, `kl=all`) | 0.50 | 0.50 | 0.25 | 0.80 | 0.911 | 1.23 | 243.8s |
| `C_v03_replay_kl` (B + `kl="replay_only"`) | 0.50 | 0.50 | 0.25 | 0.80 | 0.864 | 2.01 | 194.5s |
| `D_v03_replay_kl_lr15` (C + `slow_lr=1.5e-4`) | 0.75 | 0.75 | 0.75 | 0.80 | 0.668 | 1.99 | 194.0s |
| **`E_v03_replay_kl_mlp` (C + Attention+MLP, new default)** | **1.00** | **1.00** | **1.00** | **0.80** | **0.428** | **2.01** | **234.7s** |
| `F_v03_replay_kl_ep10` (C + `sleep_epochs=10`) | 0.75 | 0.75 | 0.75 | 0.80 | 0.682 | 2.06 | 228.4s |

### v0.2 GPU Benchmark (`Qwen/Qwen2.5-1.5B-Instruct`, Kaggle Tesla T4 `sm_75`)

Environment: `torch 2.11.0+cu130`, `transformers 5.20.2`, `peft 0.21.2`, `bitsandbytes 0.51.0` (`19/19` tests passed; `_resolve_dtype("cuda")` auto-selected `float16`).

| Mode | `init_sec` | Mem After Init | Peak VRAM | `d1_fast` | `d1_sleep` | `d2_sleep` (`D1` / `D2`) | `final_core` | Rollback Stress | `svd_diag` |
|---|---:|---:|---:|---|---|---|---|---|---|
| **FP16** (`load_in_4bit=False`) | 27.62s | 3124.1 MB | 3570.7 MB | `rolled_back` (`gate=0.9`) | `skipped` | `0.25` / `0.50` (`kl=0.875`) | **1.00** | `0.0 → 1.0` | `ok` |
| **4-bit QLoRA** (`NF4`, `gc=True`) | 5.24s | **1665.4 MB** | **2105.9 MB (−41%)** | `approved` (**4/4 recall**) | `consolidated` (`0.25`, `kl=0.660`) | `0.50` / `0.50` (`kl=1.548`) | **1.00** | `0.0 → 1.0` | `ok` |

### v0.3 GPU Benchmark (`Qwen/Qwen2.5-1.5B-Instruct`, Kaggle Tesla T4 `sm_75`, commit `d9ca3ce`)

Same environment (`21/21` tests passed; `use_reentrant` PyTorch warnings: **`8 → 0`** in both modes):

| Mode | `init_sec` | Mem After Init | Peak VRAM (train) | `d1_fast` (`recall`) | `d1_sleep` (`recall`) | `final_d1` / `final_d2` | `final_core` | Rollback Stress | `svd_diag` |
|---|---:|---:|---:|---|---|---|---|---|---|
| **FP16** (`load_in_4bit=False`) | 30.34s | 3208.7 MB | 3916.2 MB | `approved` (`0.75`) | `consolidated` (**`1.00`**) | **`0.75` / `1.00`** | **1.00** | `0.0 → 1.0` | `ok` (`934760c`)\* |
| **4-bit QLoRA** (`NF4`, `gc=True`) | 6.18s | **1749.1 MB** | **2158.2 MB (−45%)** | `approved` (`0.75`) | `consolidated` (**`1.00`**) | **`0.75` / `1.00`** | **1.00** | `0.0 → 1.0` | `ok` |

\*On `d9ca3ce`, FP16 `svd_diag` (`_build_and_check_combined()` with `combination_type="svd"`) hit `OutOfMemoryError` (`14.21 GiB`). After `934760c`, a Tesla T4 check (`nestedlora-v0-3-fp16-svd-check`, `22/22` tests passed) confirmed `ok: true` (`score: 1.0`), peaking at `14140.6 MB` (`13872.4 MB` retained, `124.97s`). Fixed in `v0.3.1` via exact low-rank QR-SVD below.

### v0.3.1 Exact Low-Rank QR-SVD (`Qwen/Qwen2.5-1.5B-Instruct`, Kaggle Tesla T4, commit `39f5764`)

Environment: `torch 2.11.0+cu130`, `transformers 5.20.2`, `peft 0.21.2`, `bitsandbytes 0.51.0` (`23/23` tests passed; `196` Attention+MLP modules; CPU max reconstruction error vs full truncated SVD on `0.5B`: **`4e-7`** in `0.873s`, `0` leaked storage tensors):

| Mode | SVD Time | Build + Gate Time | `peak_svd_only_mb` | `mem_after_svd_mb` | `combined_mb` | Leaked Tensors | `score` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v0.3.0` FP16** (PEFT full SVD, `934760c`) | — | `124.97s` | `14140.6 MB` | `13872.4 MB` | — | — | `1.00` |
| **`v0.3.1` FP16** (QR-SVD, `39f5764`) | **`0.834s`** | **`1.086s` (−99.1%)** | **`3335.6 MB` (−76.4%)** | **`3328.0 MB` (−76.0%)** | `73.86 MB` | **`0`** | **`1.00`** |
| **`v0.3.1` 4-bit QLoRA** (QR-SVD, `39f5764`)\* | **`0.802s`** | **`1.220s`** | `4658.3 MB`\* | **`1919.6 MB`** | `73.86 MB` | **`0`** | **`1.00`** |

\*In the sequential notebook, `qlora4bit` started before Python freed leftover FP16 allocations (`mem_pre_svd_mb=4658.3 MB`); `torch.cuda.empty_cache()` after QR-SVD brought `mem_after_svd_mb` down to `1919.6 MB` (`~1846 MB` base/LoRA + `73.86 MB` `combined`).

> **Persian QA Check (`Qwen/Qwen2.5-0.5B-Instruct`, CPU):** `SalienceScorer` filtered `4/4` noise/duplicate items (incl. `سلام`, `باشه مرسی`, injection, duplicate Persian fact). Both `d1_fast` and `d2_fast` dropped `core_tests` from `0.8333` (`5/6`; base missed `پایتخت ایران`) to `0.50` and were safely rolled back by `RegressionGate` (`final_core=0.8333`), pointing to `fast_lr=3e-4` cross-lingual interference on weak-Persian `0.5B` (lower `fast_lr` / `1.5B+` testing recommended).

## Roadmap

- [x] 4-bit QLoRA support via `bitsandbytes`
- [x] KL-Divergence regularization during `sleep_consolidate`
- [x] Salience scorer to filter noisy interactions before fast updates
