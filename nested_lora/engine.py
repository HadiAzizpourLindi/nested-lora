import os
from typing import Dict, List
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import NestedLoRAConfig
from .regression_gate import RegressionGate
from .replay_buffer import ReplayBuffer


class NestedLoRAEngine:
    """Multi-speed continual learning engine (Fast LoRA + Slow LoRA + Sleep Consolidation)."""

    def __init__(self, config: NestedLoRAConfig, regression_gate: RegressionGate):
        self.config = config
        self.gate = regression_gate
        self.device = config.device if torch.cuda.is_available() else "cpu"

        os.makedirs(config.workspace_dir, exist_ok=True)
        self.replay_buffer = ReplayBuffer(
            filepath=os.path.join(config.workspace_dir, "replay_buffer.jsonl"),
            max_size=config.replay_buffer_max_size,
        )
        self.pending_experiences: List[Dict[str, str]] = []

        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        ).to(self.device)

        # Initialize Fast LoRA as the primary adapter
        fast_cfg = LoraConfig(
            r=config.fast_r,
            lora_alpha=config.fast_alpha,
            target_modules=config.target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base_model, fast_cfg, adapter_name="fast")

        # Add Slow LoRA adapter
        slow_cfg = LoraConfig(
            r=config.slow_r,
            lora_alpha=config.slow_alpha,
            target_modules=config.target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model.add_adapter("slow", slow_cfg)
        self.model.set_adapter("fast")

        # Record baseline score before any updates
        self.gate.set_baseline(self.model, self.tokenizer, self.device)
        self._save_checkpoint("fast")
        self._save_checkpoint("slow")

    def _adapter_path(self, name: str) -> str:
        return os.path.join(self.config.workspace_dir, f"adapter_{name}")

    def _save_checkpoint(self, adapter_name: str) -> None:
        path = self._adapter_path(adapter_name)
        self.model.save_pretrained(path, selected_adapters=[adapter_name])

    def _rollback(self, adapter_name: str) -> None:
        nested_path = os.path.join(self._adapter_path(adapter_name), adapter_name)
        path = nested_path if os.path.exists(nested_path) else self._adapter_path(adapter_name)
        if os.path.exists(path):
            fallback = "slow" if adapter_name == "fast" else "fast"
            self.model.set_adapter(fallback)
            self.model.delete_adapter(adapter_name)
            self.model.load_adapter(path, adapter_name=adapter_name, is_trainable=True)
            self.model.set_adapter(adapter_name)

    def _train_step(
        self, adapter_name: str, samples: List[Dict[str, str]], lr: float, epochs: int = 1
    ) -> float:
        self.model.set_adapter(adapter_name)
        self.model.train()

        # Train only the target adapter parameters
        for name, param in self.model.named_parameters():
            param.requires_grad = f".{adapter_name}." in name

        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=lr
        )

        total_loss = 0.0
        steps = 0
        for _ in range(epochs):
            for sample in samples:
                text = f"User: {sample['prompt']}\nAssistant: {sample['response']}"
                inputs = self.tokenizer(
                    text, return_tensors="pt", truncation=True, max_length=512
                ).to(self.device)
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                steps += 1

        return total_loss / max(1, steps)

    def learn_fast(self, samples: List[Dict[str, str]], epochs: int = 2) -> Dict:
        """Rapid learning on new daily interactions (Fast LoRA only)."""
        loss = self._train_step("fast", samples, lr=self.config.fast_lr, epochs=epochs)
        approved, score = self.gate.check(self.model, self.tokenizer, self.device)

        if approved:
            self._save_checkpoint("fast")
            self.pending_experiences.extend(samples)
            return {"status": "approved", "loss": loss, "gate_score": score}
        else:
            self._rollback("fast")
            return {"status": "rolled_back", "loss": loss, "gate_score": score}

    def sleep_consolidate(self, epochs: int = 2) -> Dict:
        """Sleep cycle: consolidate experiences into Slow LoRA with Replay Buffer."""
        if not self.pending_experiences:
            return {"status": "skipped", "reason": "No new experiences"}

        num_replay = max(
            1, int(len(self.pending_experiences) * self.config.replay_ratio)
        )
        replay_samples = self.replay_buffer.sample(num_replay)
        combined_data = self.pending_experiences + replay_samples

        loss = self._train_step(
            "slow", combined_data, lr=self.config.slow_lr, epochs=epochs
        )
        approved, score = self.gate.check(self.model, self.tokenizer, self.device)

        if approved:
            self._save_checkpoint("slow")
            self.replay_buffer.add(self.pending_experiences)
            self.pending_experiences.clear()

            # Build combined adapter (Slow + Fast) for inference
            if "combined" in self.model.peft_config:
                self.model.set_adapter("slow")
                self.model.delete_adapter("combined")

            comb_type = "linear" if self.config.fast_r == self.config.slow_r else "svd"
            self.model.add_weighted_adapter(
                adapters=["slow", "fast"],
                weights=[0.7, 0.3],
                adapter_name="combined",
                combination_type=comb_type,
            )
            self.model.set_adapter("combined")
            return {"status": "consolidated", "loss": loss, "gate_score": score}
        else:
            self._rollback("slow")
            return {"status": "rolled_back", "loss": loss, "gate_score": score}

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 64) -> str:
        self.model.eval()
        formatted = f"User: {prompt}\nAssistant:"
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
