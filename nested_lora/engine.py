import inspect
import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import NestedLoRAConfig
from .regression_gate import RegressionGate
from .replay_buffer import ReplayBuffer
from .salience import SalienceScorer


def _dtype_kwarg(dtype: torch.dtype) -> Dict[str, torch.dtype]:
    """Use `dtype` on transformers>=4.56 and `torch_dtype` on older releases."""
    import re
    m = re.match(r"(\d+)\.(\d+)", transformers.__version__)
    major, minor = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    return {key: dtype}


def _resolve_dtype(device: str) -> torch.dtype:
    """Pick bfloat16 on Ampere+, float16 on pre-Ampere GPUs (e.g. T4), float32 on CPU."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def _load_base_model(config: NestedLoRAConfig, device: str):
    dtype = _resolve_dtype(device)
    if not config.load_in_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            **_dtype_kwarg(dtype),
        ).to(device)
        if config.gradient_checkpointing:
            sig = inspect.signature(model.gradient_checkpointing_enable)
            if "gradient_checkpointing_kwargs" in sig.parameters:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                model.gradient_checkpointing_enable()
        return model

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("load_in_4bit=True requires a CUDA-capable GPU.")

    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError(
            "4-bit QLoRA requires bitsandbytes. Install with: pip install 'nested-lora[qlora]'"
        ) from exc

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name,
        quantization_config=bnb_config,
        device_map={"": 0},
        **_dtype_kwarg(dtype),
    )
    prep_kwargs = {"use_gradient_checkpointing": config.gradient_checkpointing}
    if config.gradient_checkpointing:
        prep_sig = inspect.signature(prepare_model_for_kbit_training)
        if "gradient_checkpointing_kwargs" in prep_sig.parameters:
            prep_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    model = prepare_model_for_kbit_training(model, **prep_kwargs)
    return model


class NestedLoRAEngine:
    """Multi-speed continual learning engine (Fast LoRA + Slow LoRA + Sleep Consolidation)."""

    def __init__(
        self,
        config: NestedLoRAConfig,
        regression_gate: RegressionGate,
        salience_scorer: Optional[SalienceScorer] = None,
    ):
        self.config = config
        self.gate = regression_gate
        if salience_scorer is not None:
            self.salience_scorer: Optional[SalienceScorer] = salience_scorer
        elif config.enable_salience_filter:
            self.salience_scorer = SalienceScorer(
                threshold=config.salience_threshold,
                surprise_weight=config.salience_surprise_weight,
            )
        else:
            self.salience_scorer = None
        self.device = config.device if torch.cuda.is_available() else "cpu"

        os.makedirs(config.workspace_dir, exist_ok=True)
        self.pending_path = os.path.join(config.workspace_dir, "pending_experiences.jsonl")
        self.state_path = os.path.join(config.workspace_dir, "engine_state.json")

        self.replay_buffer = ReplayBuffer(
            filepath=os.path.join(config.workspace_dir, "replay_buffer.jsonl"),
            max_size=config.replay_buffer_max_size,
        )
        self.pending_experiences: List[Dict[str, str]] = self._load_pending()

        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Align regression gate prompt formatting with training and generation.
        if self.gate.format_prompt is None:
            self.gate.format_prompt = self._format_prompt

        base_model = _load_base_model(config, self.device)

        self._fast_cfg = LoraConfig(
            r=config.fast_r,
            lora_alpha=config.fast_alpha,
            target_modules=config.target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self._slow_cfg = LoraConfig(
            r=config.slow_r,
            lora_alpha=config.slow_alpha,
            target_modules=config.target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

        # Resume existing adapter checkpoints if present; otherwise initialize fresh adapters.
        fast_ckpt = self._find_adapter_checkpoint("fast")
        slow_ckpt = self._find_adapter_checkpoint("slow")

        if fast_ckpt is not None:
            self.model = PeftModel.from_pretrained(
                base_model, fast_ckpt, adapter_name="fast", is_trainable=True
            )
        else:
            self.model = get_peft_model(base_model, self._fast_cfg, adapter_name="fast")
            self._save_checkpoint("fast")

        if slow_ckpt is not None:
            self.model.load_adapter(slow_ckpt, adapter_name="slow", is_trainable=True)
        else:
            self.model.add_adapter("slow", self._slow_cfg)
            self._save_checkpoint("slow")

        saved_state = self._load_state()
        if saved_state.get("baseline_score") is not None:
            self.gate.baseline_score = float(saved_state["baseline_score"])
        else:
            # Always anchor the baseline to the frozen base model.
            with self.model.disable_adapter():
                self.gate.set_baseline(self.model, self.tokenizer, self.device)

        active_adapters = saved_state.get("active_adapters")
        if active_adapters and all(a in self.model.peft_config for a in active_adapters):
            self._set_active_adapters(active_adapters)
        elif not config.reset_fast_after_consolidation and saved_state.get("active_adapter") == "combined":
            ok, _ = self._build_and_check_combined()
            if not ok:
                self._set_active_adapters(["slow"])
        else:
            self._set_active_adapters(["slow", "fast"] if slow_ckpt is not None else ["fast"])

        self._save_state()

    def _adapter_path(self, name: str) -> str:
        return os.path.join(self.config.workspace_dir, f"adapter_{name}")

    def _find_adapter_checkpoint(self, adapter_name: str) -> Optional[str]:
        base = self._adapter_path(adapter_name)
        nested = os.path.join(base, adapter_name)
        for candidate in (nested, base):
            if os.path.isfile(os.path.join(candidate, "adapter_config.json")):
                return candidate
        return None

    def _save_checkpoint(self, adapter_name: str) -> None:
        path = self._adapter_path(adapter_name)
        self.model.save_pretrained(path, selected_adapters=[adapter_name])

    def _load_pending(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.pending_path):
            return []
        with open(self.pending_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _save_pending(self) -> None:
        with open(self.pending_path, "w", encoding="utf-8") as f:
            for item in self.pending_experiences:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _load_state(self) -> Dict:
        if not os.path.exists(self.state_path):
            return {}
        with open(self.state_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_state(self) -> None:
        active = self._get_active_adapters()
        payload = {
            "baseline_score": self.gate.baseline_score,
            "active_adapters": active,
            "active_adapter": active[0] if len(active) == 1 else "combined_additive",
        }
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _get_active_adapters(self) -> List[str]:
        base = getattr(self.model, "base_model", None)
        for obj in (base, self.model):
            active = getattr(obj, "active_adapters", None)
            if active:
                return list(active)
        single = getattr(self.model, "active_adapter", None)
        if isinstance(single, list):
            return list(single)
        return [single] if isinstance(single, str) else ["fast"]

    def _set_active_adapters(self, adapters: List[str]) -> None:
        if len(adapters) == 1:
            self.model.set_adapter(adapters[0])
        elif hasattr(self.model, "base_model") and hasattr(self.model.base_model, "set_adapter"):
            self.model.base_model.set_adapter(adapters)
        else:
            self.model.set_adapter(adapters)

    def _has_chat_template(self) -> bool:
        return (
            self.config.use_chat_template
            and hasattr(self.tokenizer, "apply_chat_template")
            and bool(getattr(self.tokenizer, "chat_template", None))
        )

    def _format_prompt(self, prompt: str) -> str:
        if self._has_chat_template():
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"User: {prompt}\nAssistant: "

    def _tokenize_sample(self, prompt: str, response: str) -> Dict[str, torch.Tensor]:
        prompt_text = self._format_prompt(prompt)
        eos = self.tokenizer.eos_token or ""
        resp_text = f"{response}{eos}"

        use_special = not self._has_chat_template()
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=use_special)["input_ids"]
        resp_ids = self.tokenizer(resp_text, add_special_tokens=False)["input_ids"]
        if not resp_ids and self.tokenizer.eos_token_id is not None:
            resp_ids = [self.tokenizer.eos_token_id]

        max_len = self.config.max_seq_length
        # Keep the full response whenever possible so answer tokens are never dropped.
        if len(prompt_ids) + len(resp_ids) > max_len:
            keep_prompt = max(1, max_len - len(resp_ids))
            prompt_ids = prompt_ids[-keep_prompt:]
            if len(prompt_ids) + len(resp_ids) > max_len:
                resp_ids = resp_ids[: max_len - len(prompt_ids)]

        input_ids = prompt_ids + resp_ids
        labels = [-100] * len(prompt_ids) + resp_ids
        return {
            "input_ids": torch.tensor([input_ids], dtype=torch.long, device=self.device),
            "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=self.device),
            "labels": torch.tensor([labels], dtype=torch.long, device=self.device),
        }

    def _rollback(self, adapter_name: str, restore_adapters: Optional[List[str]] = None) -> None:
        path = self._find_adapter_checkpoint(adapter_name)
        if path is not None:
            fallback = "slow" if adapter_name == "fast" else "fast"
            self.model.set_adapter(fallback)
            self.model.delete_adapter(adapter_name)
            self.model.load_adapter(path, adapter_name=adapter_name, is_trainable=True)
        target = restore_adapters if restore_adapters is not None else [adapter_name]
        valid = [a for a in target if a in self.model.peft_config]
        if valid:
            self._set_active_adapters(valid)

    def _reset_adapter(self, adapter_name: str, lora_cfg: LoraConfig) -> None:
        fallback = "slow" if adapter_name == "fast" else "fast"
        self.model.set_adapter(fallback)
        self.model.delete_adapter(adapter_name)
        self.model.add_adapter(adapter_name, lora_cfg)
        self._save_checkpoint(adapter_name)

    def _find_qr_svd_modules(self, adapters: List[str]) -> Optional[List[torch.nn.Module]]:
        """Return LoRA modules eligible for exact low-rank QR-SVD, or None to trigger fallback."""
        modules: List[torch.nn.Module] = []
        for module in self.model.modules():
            lora_a = getattr(module, "lora_A", None)
            lora_b = getattr(module, "lora_B", None)
            scaling = getattr(module, "scaling", None)
            if lora_a is None or lora_b is None or scaling is None:
                continue
            if not all(a in lora_a and a in lora_b and a in scaling for a in adapters):
                continue
            if getattr(module, "fan_in_fan_out", False):
                return None
            use_dora = getattr(module, "use_dora", {}) or {}
            if any(use_dora.get(a, False) for a in adapters):
                return None
            modules.append(module)
        return modules if modules else None

    @torch.no_grad()
    def _combine_adapters_qr_svd(
        self,
        adapters: List[str],
        weights: List[float],
        adapter_name: str,
        modules: List[torch.nn.Module],
    ) -> None:
        """Exact low-rank QR-SVD combination avoiding full d_out x d_in SVD matrices and view leaks."""
        comb_r = max(self.config.fast_r, self.config.slow_r)
        comb_cfg = LoraConfig(
            r=comb_r,
            lora_alpha=comb_r,
            target_modules=self.config.target_modules,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model.add_adapter(adapter_name, comb_cfg)

        for module in modules:
            b_parts = []
            a_parts = []
            ref_dtype = module.lora_A[adapters[0]].weight.dtype
            for adapter, weight in zip(adapters, weights):
                scale = float(module.scaling[adapter])
                a_w = module.lora_A[adapter].weight.detach().float()
                b_w = module.lora_B[adapter].weight.detach().float()
                b_parts.append(b_w * (weight * scale))
                a_parts.append(a_w)

            b_cat = torch.cat(b_parts, dim=1)          # (d_out, k)
            a_cat_t = torch.cat(a_parts, dim=0).t()    # (d_in, k)
            q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_cat_t, mode="reduced")

            core = r_b @ r_a.t()                       # (k_b, k_a), e.g. 24x24
            u_m, s_vals, vh_m = torch.linalg.svd(core, full_matrices=False)
            actual_r = min(comb_r, s_vals.shape[0])
            sqrt_s = torch.sqrt(s_vals[:actual_r].clamp_min(0.0))

            b_c = (q_b @ (u_m[:, :actual_r] * sqrt_s.unsqueeze(0))).contiguous()
            a_c = ((vh_m[:actual_r, :] * sqrt_s.unsqueeze(1)) @ q_a.t()).contiguous()

            comb_scale = float(module.scaling[adapter_name])
            if comb_scale != 1.0 and comb_scale != 0.0:
                b_c = b_c / comb_scale

            a_dst = module.lora_A[adapter_name].weight
            b_dst = module.lora_B[adapter_name].weight
            if a_dst.dtype != ref_dtype:
                a_dst.data = a_dst.data.to(ref_dtype)
            if b_dst.dtype != ref_dtype:
                b_dst.data = b_dst.data.to(ref_dtype)
            a_dst.data.zero_()
            b_dst.data.zero_()
            b_dst.data[:, :actual_r].copy_(b_c.to(device=b_dst.device, dtype=b_dst.dtype))
            a_dst.data[:actual_r, :].copy_(a_c.to(device=a_dst.device, dtype=a_dst.dtype))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _build_and_check_combined(self) -> Tuple[bool, float]:
        if "combined" in self.model.peft_config:
            self.model.set_adapter("slow")
            self.model.delete_adapter("combined")

        adapters = ["slow", "fast"]
        weights = [0.7, 0.3]
        comb_type = "linear" if self.config.fast_r == self.config.slow_r else "svd"
        qr_modules = self._find_qr_svd_modules(adapters) if comb_type == "svd" else None

        if qr_modules is not None:
            self._combine_adapters_qr_svd(adapters, weights, "combined", qr_modules)
        else:
            saved_dtypes: Dict[str, torch.dtype] = {}
            try:
                with torch.no_grad():
                    if (not self.config.load_in_4bit) and comb_type == "svd":
                        for name, param in self.model.named_parameters():
                            if "lora_" in name and param.dtype in (torch.bfloat16, torch.float16):
                                saved_dtypes[name] = param.dtype
                                param.data = param.data.to(torch.float32)
                    self.model.add_weighted_adapter(
                        adapters=adapters,
                        weights=weights,
                        adapter_name="combined",
                        combination_type=comb_type,
                    )
            finally:
                if saved_dtypes:
                    restore_dtype = next(iter(saved_dtypes.values()))
                    for name, param in self.model.named_parameters():
                        if name in saved_dtypes:
                            param.data = param.data.to(saved_dtypes[name])
                        elif "lora_" in name and ".combined." in name and param.dtype != restore_dtype:
                            param.data = param.data.to(restore_dtype)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self.model.set_adapter("combined")
        approved, score = self.gate.check(self.model, self.tokenizer, self.device)
        if not approved:
            self.model.set_adapter("slow")
            self.model.delete_adapter("combined")
        return approved, score

    @torch.no_grad()
    def _compute_response_loss(self, sample: Dict[str, str], active_adapters: List[str]) -> float:
        prev_active = self._get_active_adapters()
        was_training = self.model.training
        self._set_active_adapters(active_adapters)
        self.model.eval()
        try:
            batch = self._tokenize_sample(sample["prompt"], sample["response"])
            return float(self.model(**batch).loss.item())
        finally:
            if prev_active:
                self._set_active_adapters(prev_active)
            if was_training:
                self.model.train()

    @staticmethod
    def _compute_kl_loss(
        cur_logits: torch.Tensor, ref_logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        shift_cur = cur_logits[:, :-1, :].float()
        shift_ref = ref_logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        if not mask.any():
            return torch.tensor(0.0, device=cur_logits.device)

        log_p_cur = F.log_softmax(shift_cur[mask], dim=-1)
        p_ref = F.softmax(shift_ref[mask], dim=-1)
        return F.kl_div(log_p_cur, p_ref, reduction="batchmean").clamp_min(0.0)

    def _train_loop(
        self,
        adapter_name: str,
        samples: List[Dict[str, str]],
        lr: float,
        epochs: int = 1,
        active_adapters: Optional[List[str]] = None,
        kl_weight: float = 0.0,
        kl_mask: Optional[List[bool]] = None,
    ) -> Dict[str, float]:
        targets = active_adapters if active_adapters is not None else [adapter_name]
        self._set_active_adapters(targets)
        self.model.train()

        # Train only the target adapter parameters while keeping base and other adapters frozen.
        for name, param in self.model.named_parameters():
            param.requires_grad = f".{adapter_name}." in name

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr)
        total_steps = max(0, epochs * len(samples))
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps, eta_min=lr * 0.1
            )
            if self.config.use_cosine_lr and total_steps > 1
            else None
        )

        total_loss = 0.0
        total_ce = 0.0
        total_kl = 0.0
        steps = 0
        kl_steps = 0
        indices = list(range(len(samples)))
        for _ in range(epochs):
            if self.config.shuffle_per_epoch and len(indices) > 1:
                random.shuffle(indices)
            for idx in indices:
                sample = samples[idx]
                apply_kl = kl_weight > 0.0 and (kl_mask is None or kl_mask[idx])
                batch = self._tokenize_sample(sample["prompt"], sample["response"])
                ref_logits = None
                if apply_kl:
                    with torch.no_grad():
                        was_training = self.model.training
                        self.model.eval()
                        try:
                            with self.model.disable_adapter():
                                ref_logits = self.model(
                                    input_ids=batch["input_ids"],
                                    attention_mask=batch["attention_mask"],
                                ).logits.detach()
                        finally:
                            if was_training:
                                self.model.train()

                outputs = self.model(**batch)
                ce_loss = outputs.loss
                if ref_logits is not None:
                    kl_loss = self._compute_kl_loss(outputs.logits, ref_logits, batch["labels"])
                    loss = ce_loss + kl_weight * kl_loss
                    total_kl += kl_loss.item()
                    kl_steps += 1
                else:
                    loss = ce_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                total_loss += loss.item()
                total_ce += ce_loss.item()
                steps += 1

        denom = max(1, steps)
        return {
            "loss": total_loss / denom,
            "ce_loss": total_ce / denom,
            "kl_loss": total_kl / kl_steps if kl_steps > 0 else 0.0,
        }

    def _train_step(
        self,
        adapter_name: str,
        samples: List[Dict[str, str]],
        lr: float,
        epochs: int = 1,
        active_adapters: Optional[List[str]] = None,
    ) -> float:
        return self._train_loop(
            adapter_name,
            samples,
            lr=lr,
            epochs=epochs,
            active_adapters=active_adapters,
        )["loss"]

    def learn_fast(self, samples: List[Dict[str, str]], epochs: Optional[int] = None) -> Dict:
        """Rapid learning on new daily interactions (Fast LoRA on top of frozen Slow LoRA)."""
        eff_epochs = self.config.fast_epochs if epochs is None else epochs
        prev_active = self._get_active_adapters()
        wake_adapters = ["slow", "fast"] if "slow" in self.model.peft_config else ["fast"]

        rejected: List[Dict] = []
        if self.salience_scorer is not None:
            existing = list(self.pending_experiences) + list(self.replay_buffer.buffer)
            surprise_fn = (
                (lambda s: self._compute_response_loss(s, wake_adapters))
                if self.salience_scorer.surprise_weight > 0.0
                else None
            )
            accepted_samples, rejected = self.salience_scorer.filter(
                samples, existing_samples=existing, surprise_fn=surprise_fn
            )
            if not accepted_samples:
                return {
                    "status": "skipped",
                    "reason": "No salient experiences",
                    "accepted": 0,
                    "filtered": len(rejected),
                    "filtered_details": rejected,
                }
        else:
            accepted_samples = samples

        metrics = self._train_loop(
            "fast",
            accepted_samples,
            lr=self.config.fast_lr,
            epochs=eff_epochs,
            active_adapters=wake_adapters,
        )
        loss = metrics["loss"]
        approved, score = self.gate.check(self.model, self.tokenizer, self.device)

        extra = {
            "accepted": len(accepted_samples),
            "filtered": len(rejected),
            "filtered_details": rejected,
        }
        if approved:
            self._save_checkpoint("fast")
            self.pending_experiences.extend(accepted_samples)
            self._save_pending()
            self._save_state()
            return {"status": "approved", "loss": loss, "gate_score": score, **extra}

        self._rollback("fast", restore_adapters=prev_active)
        self._save_state()
        return {"status": "rolled_back", "loss": loss, "gate_score": score, **extra}

    def sleep_consolidate(self, epochs: Optional[int] = None) -> Dict:
        """Sleep cycle: consolidate experiences into Slow LoRA with Replay Buffer and optional KL penalty."""
        if not self.pending_experiences:
            return {"status": "skipped", "reason": "No new experiences"}
        if self.config.kl_reference not in ("base", "none"):
            raise ValueError(f"Unsupported kl_reference: {self.config.kl_reference!r}")
        if self.config.kl_apply_to not in ("all", "replay_only"):
            raise ValueError(f"Unsupported kl_apply_to: {self.config.kl_apply_to!r}")

        eff_epochs = self.config.sleep_epochs if epochs is None else epochs
        prev_active = self._get_active_adapters()
        num_replay = max(
            self.config.min_replay_samples,
            math.ceil(len(self.pending_experiences) * self.config.replay_ratio),
        )
        replay_samples = self.replay_buffer.sample(num_replay)
        combined_data = self.pending_experiences + replay_samples

        effective_kl_weight = (
            self.config.kl_weight if self.config.kl_reference == "base" else 0.0
        )
        kl_mask = (
            ([False] * len(self.pending_experiences) + [True] * len(replay_samples))
            if self.config.kl_apply_to == "replay_only"
            else None
        )
        metrics = self._train_loop(
            "slow",
            combined_data,
            lr=self.config.slow_lr,
            epochs=eff_epochs,
            active_adapters=["slow"],
            kl_weight=effective_kl_weight,
            kl_mask=kl_mask,
        )
        loss_info = {
            "loss": metrics["loss"],
            "ce_loss": metrics["ce_loss"],
            "kl_loss": metrics["kl_loss"],
            "replay_used": len(replay_samples),
        }
        approved, score = self.gate.check(self.model, self.tokenizer, self.device)

        if not approved:
            self._rollback("slow", restore_adapters=prev_active)
            self._save_state()
            return {"status": "rolled_back", "stage": "slow", **loss_info, "gate_score": score}

        if self.config.reset_fast_after_consolidation:
            self._save_checkpoint("slow")
            self.replay_buffer.add(self.pending_experiences)
            self.pending_experiences.clear()
            self._save_pending()
            self._reset_adapter("fast", self._fast_cfg)
            self._set_active_adapters(["slow"])
            self._save_state()
            return {"status": "consolidated", **loss_info, "gate_score": score}

        comb_approved, comb_score = self._build_and_check_combined()
        if not comb_approved:
            self._rollback("slow", restore_adapters=prev_active)
            self._save_state()
            return {
                "status": "rolled_back",
                "stage": "combined",
                **loss_info,
                "gate_score": comb_score,
            }

        self._save_checkpoint("slow")
        self.replay_buffer.add(self.pending_experiences)
        self.pending_experiences.clear()
        self._save_pending()
        self._save_state()
        return {"status": "consolidated", **loss_info, "gate_score": comb_score}

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 64) -> str:
        self.model.eval()
        formatted = self._format_prompt(prompt)
        use_special = not self._has_chat_template()
        inputs = self.tokenizer(
            formatted, return_tensors="pt", add_special_tokens=use_special
        ).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
