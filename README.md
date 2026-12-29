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
python examples/demo.py
```

## Running Tests

```bash
pip install pytest
pytest -v
```

## Roadmap

- [ ] 4-bit QLoRA support via `bitsandbytes`
- [x] KL-Divergence regularization during `sleep_consolidate`
- [x] Salience scorer to filter noisy interactions before fast updates
