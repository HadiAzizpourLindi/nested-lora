import torch
from nested_lora.regression_gate import RegressionGate


class DummyBatch(dict):
    def to(self, device):
        return self


class DummyTokenizer:
    eos_token_id = 0

    def __call__(self, text, return_tensors="pt"):
        return DummyBatch({"input_ids": torch.tensor([[1, 2, 3]])})

    def decode(self, token_ids, skip_special_tokens=True):
        return self._next_output


class DummyModel:
    def eval(self):
        return self

    def generate(self, **kwargs):
        return torch.tensor([[1, 2, 3, 4, 5]])


def test_regression_gate_approves_when_score_stable():
    suite = [
        {"prompt": "2+2?", "expected_substring": "4"},
        {"prompt": "Capital of France?", "expected_substring": "Paris"},
    ]
    gate = RegressionGate(eval_suite=suite, max_allowed_drop=0.05)
    model = DummyModel()
    tokenizer = DummyTokenizer()

    tokenizer._next_output = "The answer is 4 and Paris"
    baseline = gate.set_baseline(model, tokenizer, device="cpu")
    assert baseline == 1.0

    approved, score = gate.check(model, tokenizer, device="cpu")
    assert approved is True
    assert score == 1.0


def test_regression_gate_rejects_when_score_drops():
    suite = [
        {"prompt": "2+2?", "expected_substring": "4"},
        {"prompt": "Capital of France?", "expected_substring": "Paris"},
    ]
    gate = RegressionGate(eval_suite=suite, max_allowed_drop=0.05)
    model = DummyModel()
    tokenizer = DummyTokenizer()

    tokenizer._next_output = "4 and Paris"
    gate.set_baseline(model, tokenizer, device="cpu")

    tokenizer._next_output = "I forgot everything"
    approved, score = gate.check(model, tokenizer, device="cpu")
    assert approved is False
    assert score == 0.0


def test_regression_gate_word_boundary_avoids_partial_match():
    suite = [
        {"prompt": "2+2?", "expected_substring": "4"},
        {"prompt": "12+15?", "expected_substring": "27"},
    ]
    gate = RegressionGate(eval_suite=suite, max_allowed_drop=0.05)
    model = DummyModel()
    tokenizer = DummyTokenizer()

    tokenizer._next_output = "The answer is 42 in 1927"
    assert gate.evaluate(model, tokenizer, device="cpu") == 0.0

    tokenizer._next_output = "4, and 27."
    assert gate.evaluate(model, tokenizer, device="cpu") == 1.0


def test_regression_gate_uses_format_prompt_hook():
    seen = []

    class RecordingTokenizer(DummyTokenizer):
        def __call__(self, text, return_tensors="pt"):
            seen.append(text)
            return super().__call__(text, return_tensors=return_tensors)

    suite = [{"prompt": "2+2?", "expected_substring": "4"}]
    gate = RegressionGate(
        eval_suite=suite,
        format_prompt=lambda p: f"<user>{p}</user><assistant>",
    )
    tokenizer = RecordingTokenizer()
    tokenizer._next_output = "4"
    assert gate.evaluate(DummyModel(), tokenizer, device="cpu") == 1.0
    assert seen == ["<user>2+2?</user><assistant>"]
