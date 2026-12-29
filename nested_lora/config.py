from dataclasses import dataclass, field
from typing import List


@dataclass
class NestedLoRAConfig:
    base_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    workspace_dir: str = "./nested_workspace"

    # Fast LoRA: rapid adaptation on daily interactions
    fast_r: int = 8
    fast_alpha: int = 16
    fast_lr: float = 3e-4
    fast_epochs: int = 6

    # Slow LoRA: stable consolidation during sleep cycles
    slow_r: int = 16
    slow_alpha: int = 32
    slow_lr: float = 1e-4
    sleep_epochs: int = 8

    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Prompt formatting & consolidation behavior
    use_chat_template: bool = True
    reset_fast_after_consolidation: bool = True
    use_cosine_lr: bool = True
    shuffle_per_epoch: bool = True
    max_seq_length: int = 512

    # KL-Divergence regularization during sleep_consolidate()
    kl_weight: float = 0.05
    kl_reference: str = "base"  # "base" or "none"
    kl_apply_to: str = "replay_only"  # "all" or "replay_only"

    # Salience scorer before learn_fast()
    enable_salience_filter: bool = True
    salience_threshold: float = 0.35
    salience_surprise_weight: float = 0.4

    # Optional 4-bit QLoRA (requires CUDA + bitsandbytes)
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    gradient_checkpointing: bool = False

    # Replay buffer and regression gate settings
    replay_buffer_max_size: int = 1000
    replay_ratio: float = 0.5
    min_replay_samples: int = 2
    max_allowed_drop: float = 0.05
    device: str = "cuda"
