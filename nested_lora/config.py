from dataclasses import dataclass, field
from typing import List


@dataclass
class NestedLoRAConfig:
    base_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    workspace_dir: str = "./nested_workspace"

    # Fast LoRA: rapid adaptation on daily interactions
    fast_r: int = 8
    fast_alpha: int = 16
    fast_lr: float = 2e-4

    # Slow LoRA: stable consolidation during sleep cycles
    slow_r: int = 16
    slow_alpha: int = 32
    slow_lr: float = 5e-5

    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Replay buffer and regression gate settings
    replay_buffer_max_size: int = 1000
    replay_ratio: float = 0.4
    max_allowed_drop: float = 0.05
    device: str = "cuda"
