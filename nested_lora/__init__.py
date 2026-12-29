from .config import NestedLoRAConfig
from .regression_gate import RegressionGate
from .replay_buffer import ReplayBuffer
from .salience import SalienceScorer

__all__ = [
    "NestedLoRAConfig",
    "NestedLoRAEngine",
    "RegressionGate",
    "ReplayBuffer",
    "SalienceScorer",
]


def __getattr__(name: str):
    if name == "NestedLoRAEngine":
        from .engine import NestedLoRAEngine
        return NestedLoRAEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
