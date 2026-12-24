"""Rollback flags for the Phase 6 runtime experiments (docs/strategy/06-refactor.md section 6).

OS-free: no OS imports, so this module stays importable on a CPU-only audit
host and inside the simulator. Every flag defaults to CURRENT-COMPATIBLE
behavior, so deploying this module changes nothing until a flag is explicitly
turned on:

  ranker_mode      off | shadow | fixture   default "off"
                   off     - the learned ranker is never consulted (current rules-only behavior)
                   shadow  - the ranker scores recorded observations and logs; never dispatches
                   fixture - the ranker runs against recorded fixtures only; never dispatches
  endpoint_frames  int > 0                         default 16
                   Quiet 32 ms frames before end-of-speech endpointing. 16 matches the
                   current local_voice.listen behavior (capture's own default is 24).
  vision_fallback  bool                            default False
                   Gates the proposed visual-fallback recapture path in
                   windows_vision.Verifier. False preserves current behavior.

Rollback design (spec): keep the last known-good rules, model and manifests;
failure or cancellation invalidates queued dependent actions; never rewind
already applied user edits automatically. These flags are the switch surface
for that rollback: resetting them to default() restores current behavior.
"""
from dataclasses import dataclass
from typing import Dict, Mapping

RANKER_MODES = ("off", "shadow", "fixture")
DEFAULT_RANKER_MODE = "off"
DEFAULT_ENDPOINT_FRAMES = 16   # matches local_voice.listen's current silence=16
DEFAULT_VISION_FALLBACK = False

_FLAG_NAMES = ("ranker_mode", "endpoint_frames", "vision_fallback")


@dataclass(frozen=True)
class Flags:
    """The three proposed rollback flags, validated on construction."""

    ranker_mode: str = DEFAULT_RANKER_MODE
    endpoint_frames: int = DEFAULT_ENDPOINT_FRAMES
    vision_fallback: bool = DEFAULT_VISION_FALLBACK

    def __post_init__(self):
        if not isinstance(self.ranker_mode, str) or self.ranker_mode not in RANKER_MODES:
            raise ValueError(
                "ranker_mode must be one of %r, got %r" % (RANKER_MODES, self.ranker_mode))
        # bool is a subclass of int; reject it explicitly for endpoint_frames.
        if (isinstance(self.endpoint_frames, bool)
                or not isinstance(self.endpoint_frames, int)
                or self.endpoint_frames <= 0):
            raise ValueError(
                "endpoint_frames must be a positive int, got %r" % (self.endpoint_frames,))
        if not isinstance(self.vision_fallback, bool):
            raise ValueError(
                "vision_fallback must be a bool, got %r" % (self.vision_fallback,))

    @staticmethod
    def default() -> "Flags":
        """Current-compatible defaults: ranker off, 16 endpoint frames, no vision fallback."""
        return Flags()

    def to_dict(self) -> Dict[str, object]:
        """Persistable plain-dict form (JSON-safe)."""
        return {
            "ranker_mode": self.ranker_mode,
            "endpoint_frames": self.endpoint_frames,
            "vision_fallback": self.vision_fallback,
        }

    @staticmethod
    def from_dict(data: Mapping[str, object]) -> "Flags":
        """Rebuild Flags from a persisted dict.

        Missing keys fall back to the current-compatible defaults; unknown keys
        are rejected so a typo cannot silently keep an experiment enabled.
        Invalid values are rejected by the constructor's validation.
        """
        if not isinstance(data, Mapping):
            raise ValueError("flags payload must be a mapping, got %r" % (type(data),))
        unknown = set(data) - set(_FLAG_NAMES)
        if unknown:
            raise ValueError("unknown flag keys: %r" % (sorted(unknown),))
        return Flags(
            ranker_mode=data.get("ranker_mode", DEFAULT_RANKER_MODE),
            endpoint_frames=data.get("endpoint_frames", DEFAULT_ENDPOINT_FRAMES),
            vision_fallback=data.get("vision_fallback", DEFAULT_VISION_FALLBACK),
        )

    def replaced(self, **changes) -> "Flags":
        """Return a copy with the given changes, re-validated."""
        merged = self.to_dict()
        merged.update(changes)
        return Flags.from_dict(merged)
