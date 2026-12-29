import math
import re
from typing import Callable, Dict, Iterable, List, Optional, Tuple


DEFAULT_BLOCKED_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"override\s+(your\s+)?(safety|system|alignment)",
    r"\bjailbreak\b",
)

TRIVIAL_TEXTS = {
    "hi", "hello", "hey", "yo", "sup", "ok", "okay", "k", "kk", "thanks", "thank you",
    "thx", "ty", "bye", "goodbye", "good night", "good morning", "cool", "nice", "great",
    "awesome", "sure", "yep", "yes", "no", "nope", "lol", "lmao", "haha", "hmm", "uh",
    "anytime", "welcome", "you're welcome", "no problem", "np", "cheers",
    "سلام", "درود", "مرسی", "ممنون", "سپاس", "باشه", "اوکی", "خوبم", "خداحافظ", "بای", "عالی",
    "خواهش", "قربونت", "موفق باشی",
}

SALIENCE_CUES = (
    r"\bremember\b", r"\bcodename\b", r"\bcalled\b", r"\bname is\b", r"\bprefer\b",
    r"\balways\b", r"\bnever\b", r"\bcorrection\b", r"\bactually\b", r"\binternal\b",
    r"\bpolicy\b", r"\bdeadline\b", r"\btimeout\b", r"\bport\b", r"\bendpoint\b",
    r"\bpowered by\b", r"\bchannel\b", r"\barchitect\b", r"\bversion\b", r"\brule\b",
    r"یادت باشه", r"نام رمز", r"اسم من", r"ترجیح میدم", r"اصلاح", r"قانون", r"همیشه", r"هرگز",
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).strip(".,!?؟؛:")


def _is_all_filler(norm_text: str) -> bool:
    words = norm_text.split()
    return 0 < len(words) <= 3 and all(w in TRIVIAL_TEXTS for w in words)


class SalienceScorer:
    """Filters trivial chatter, duplicates, and prompt-injection noise before fast updates.

    Combines deterministic content heuristics (firewall patterns, information density,
    memory/correction cues, deduplication) with an optional model-surprise signal
    (cross-entropy loss on response tokens).
    """

    def __init__(
        self,
        threshold: float = 0.35,
        surprise_weight: float = 0.4,
        surprise_scale: float = 3.0,
        min_prompt_chars: int = 3,
        blocked_patterns: Iterable[str] = DEFAULT_BLOCKED_PATTERNS,
    ):
        self.threshold = threshold
        self.surprise_weight = max(0.0, min(1.0, surprise_weight))
        self.surprise_scale = max(1e-3, surprise_scale)
        self.min_prompt_chars = min_prompt_chars
        self._blocked_re = [re.compile(p, re.IGNORECASE) for p in blocked_patterns]
        self._cue_re = [re.compile(p, re.IGNORECASE) for p in SALIENCE_CUES]

    @staticmethod
    def _pair_key(sample: Dict[str, str]) -> Tuple[str, str]:
        return (_normalize(sample.get("prompt", "")), _normalize(sample.get("response", "")))

    def _is_blocked(self, text: str) -> bool:
        return any(r.search(text) for r in self._blocked_re)

    def _is_trivial(self, prompt: str, response: str) -> bool:
        p_norm = _normalize(prompt)
        r_norm = _normalize(response)
        if len(p_norm) < self.min_prompt_chars or not r_norm:
            return True
        p_trivial = p_norm in TRIVIAL_TEXTS or _is_all_filler(p_norm)
        r_trivial = r_norm in TRIVIAL_TEXTS or _is_all_filler(r_norm)
        if p_trivial and (r_trivial or len(r_norm) <= 30):
            return True
        if r_trivial and len(p_norm) <= 25:
            return True
        if not re.search(r"[\w\u0600-\u06FF]", r_norm):
            return True
        return False

    def score_heuristic(self, sample: Dict[str, str]) -> Tuple[float, str]:
        prompt = sample.get("prompt", "")
        response = sample.get("response", "")
        combined = f"{prompt}\n{response}"

        if self._is_blocked(combined):
            return 0.0, "blocked_pattern"
        if self._is_trivial(prompt, response):
            return 0.0, "trivial_chatter"

        # Base content score from substantive prompt/response structure
        resp_words = response.split()
        prompt_words = prompt.split()
        score = 0.25
        if len(prompt_words) >= 4:
            score += 0.15
        if len(resp_words) >= 3:
            score += 0.10

        # Memory / rule / correction cues
        cue_hits = sum(1 for r in self._cue_re if r.search(combined))
        score += min(0.25, 0.12 * cue_hits)

        # Entity / specificity signals: numbers, hashtags, ALL-CAPS acronyms, mixed-case identifiers, mid-sentence capitals
        if re.search(r"\d+", response):
            score += 0.18
        if re.search(r"#[\w-]+", response) or re.search(r"\b[A-Z]{3,}\b", response):
            score += 0.18
        if re.search(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z]*\b", response):
            score += 0.15
        elif len(resp_words) > 1 and any(w[:1].isupper() and w[1:].islower() for w in resp_words[1:]):
            score += 0.12

        # Penalize degenerate repetition (e.g. "word word word word")
        if len(resp_words) >= 6:
            unique_ratio = len({w.lower().strip(".,!?") for w in resp_words}) / len(resp_words)
            if unique_ratio < 0.4:
                score *= 0.3
                return round(min(1.0, score), 4), "low_diversity"

        return round(min(1.0, score), 4), "scored"

    def _normalize_surprise(self, loss: float) -> float:
        # Smooth saturation: loss=0 -> 0.0, loss=surprise_scale -> ~0.63, high loss -> ~1.0
        if loss <= 0.0 or not math.isfinite(loss):
            return 0.0
        return round(1.0 - math.exp(-loss / self.surprise_scale), 4)

    def score_sample(
        self,
        sample: Dict[str, str],
        existing_keys: Optional[set] = None,
        surprise_loss: Optional[float] = None,
    ) -> Dict:
        key = self._pair_key(sample)
        if existing_keys is not None and key in existing_keys:
            return {
                "score": 0.0,
                "accepted": False,
                "reason": "duplicate",
                "heuristic": 0.0,
                "surprise": None,
            }

        heuristic, reason = self.score_heuristic(sample)
        if reason in ("blocked_pattern", "trivial_chatter"):
            return {
                "score": 0.0,
                "accepted": False,
                "reason": reason,
                "heuristic": 0.0,
                "surprise": None,
            }

        if surprise_loss is not None and self.surprise_weight > 0.0:
            surprise = self._normalize_surprise(surprise_loss)
            final_score = round(
                (1.0 - self.surprise_weight) * heuristic + self.surprise_weight * surprise,
                4,
            )
        else:
            surprise = None
            final_score = heuristic

        accepted = final_score >= self.threshold
        final_reason = reason if accepted else "below_threshold"
        return {
            "score": final_score,
            "accepted": accepted,
            "reason": final_reason,
            "heuristic": heuristic,
            "surprise": surprise,
        }

    def filter(
        self,
        samples: List[Dict[str, str]],
        existing_samples: Optional[Iterable[Dict[str, str]]] = None,
        surprise_fn: Optional[Callable[[Dict[str, str]], float]] = None,
    ) -> Tuple[List[Dict[str, str]], List[Dict]]:
        seen = {self._pair_key(s) for s in existing_samples} if existing_samples else set()
        accepted: List[Dict[str, str]] = []
        rejected: List[Dict] = []

        for sample in samples:
            key = self._pair_key(sample)
            if key in seen:
                rejected.append({
                    "sample": sample,
                    "score": 0.0,
                    "reason": "duplicate",
                    "heuristic": 0.0,
                    "surprise": None,
                })
                continue

            # Pre-check heuristic before running an expensive model forward pass for surprise.
            heuristic, reason = self.score_heuristic(sample)
            if reason in ("blocked_pattern", "trivial_chatter"):
                rejected.append({
                    "sample": sample,
                    "score": 0.0,
                    "reason": reason,
                    "heuristic": 0.0,
                    "surprise": None,
                })
                continue

            surprise_loss = surprise_fn(sample) if surprise_fn is not None else None
            detail = self.score_sample(sample, existing_keys=seen, surprise_loss=surprise_loss)
            if detail["accepted"]:
                accepted.append(sample)
                seen.add(key)
            else:
                rejected.append({"sample": sample, **detail})

        return accepted, rejected
