# NestedLoRA

Practical continual learning for local LLMs inspired by **Nested Learning** and biological **Complementary Learning Systems**.

Instead of naive online fine-tuning (which causes catastrophic forgetting), `NestedLoRA` freezes the base model and orchestrates two LoRA adapters operating at different frequencies:

- **Fast LoRA (Hippocampus):** Rapidly absorbs new daily facts and user interactions.
- **Slow LoRA (Neocortex):** Consolidates verified knowledge during offline `sleep_consolidate()` cycles using a persistent **Replay Buffer** (Reservoir Sampling).
- **Regression Gate:** Automatically evaluates core reasoning/knowledge after every update and rolls back weights if degradation exceeds your threshold.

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
- [ ] KL-Divergence regularization during `sleep_consolidate`
- [ ] Salience scorer to filter noisy interactions before fast updates
