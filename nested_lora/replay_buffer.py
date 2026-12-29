import json
import os
import random
from typing import Dict, List


class ReplayBuffer:
    """Persistent replay buffer using Reservoir Sampling to prevent catastrophic forgetting."""

    def __init__(self, filepath: str, max_size: int = 1000):
        self.filepath = filepath
        self.meta_filepath = f"{filepath}.meta.json"
        self.max_size = max_size
        self.buffer: List[Dict[str, str]] = []
        self.seen_count = 0
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.filepath):
            with open(self.filepath, "r", encoding="utf-8") as f:
                self.buffer = [json.loads(line) for line in f if line.strip()]
            self.seen_count = len(self.buffer)
        if os.path.exists(self.meta_filepath):
            with open(self.meta_filepath, "r", encoding="utf-8") as f:
                meta = json.load(f)
            saved_seen = int(meta.get("seen_count", len(self.buffer)))
            self.seen_count = max(saved_seen, len(self.buffer))

    def _save(self) -> None:
        parent = os.path.dirname(self.filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            for item in self.buffer:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with open(self.meta_filepath, "w", encoding="utf-8") as f:
            json.dump({"seen_count": self.seen_count}, f)

    def add(self, samples: List[Dict[str, str]]) -> None:
        """Add new samples using Reservoir Sampling."""
        for sample in samples:
            self.seen_count += 1
            if len(self.buffer) < self.max_size:
                self.buffer.append(sample)
            else:
                idx = random.randint(0, self.seen_count - 1)
                if idx < self.max_size:
                    self.buffer[idx] = sample
        self._save()

    def sample(self, k: int) -> List[Dict[str, str]]:
        if not self.buffer:
            return []
        return random.sample(self.buffer, min(k, len(self.buffer)))
