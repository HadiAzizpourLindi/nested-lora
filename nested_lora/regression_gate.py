from typing import Dict, List, Optional, Tuple
import torch


class RegressionGate:
    """Automated evaluation gate to prevent degradation of core skills."""

    def __init__(self, eval_suite: List[Dict[str, str]], max_allowed_drop: float = 0.05):
        """
        eval_suite: List of dicts with 'prompt' and 'expected_substring' keys.
        """
        self.eval_suite = eval_suite
        self.max_allowed_drop = max_allowed_drop
        self.baseline_score: Optional[float] = None

    @torch.no_grad()
    def evaluate(self, model, tokenizer, device: str = "cuda") -> float:
        model.eval()
        passed = 0
        for case in self.eval_suite:
            inputs = tokenizer(case["prompt"], return_tensors="pt").to(device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            if case["expected_substring"].lower() in generated.lower():
                passed += 1

        score = passed / max(1, len(self.eval_suite))
        return score

    def set_baseline(self, model, tokenizer, device: str = "cuda") -> float:
        self.baseline_score = self.evaluate(model, tokenizer, device)
        return self.baseline_score

    def check(self, model, tokenizer, device: str = "cuda") -> Tuple[bool, float]:
        current_score = self.evaluate(model, tokenizer, device)
        if self.baseline_score is None:
            self.baseline_score = current_score
            return True, current_score

        allowed_floor = self.baseline_score - self.max_allowed_drop
        approved = current_score >= allowed_floor
        return approved, current_score
