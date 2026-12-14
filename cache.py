"""Request-local residual reuse in PixArt, with an explicit decision before attention."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

from torch import nn

from probe import modulated, relative


@dataclass(frozen=True)
class Policy:
    start: int
    stop: int  # half-open range, like a Python slice
    interval: int = 0  # zero means adaptive
    early: float = 0.0
    late: float = 0.0

    def __post_init__(self):
        if not 0 <= self.start < self.stop <= 28:
            raise ValueError("Invalid span")
        if self.interval:
            if self.interval not in (1, 2, 3, 4) or self.early or self.late:
                raise ValueError("Use k=1..4 without thresholds")
        elif not all(math.isfinite(x) and x > 0 for x in (self.early, self.late)):
            raise ValueError("Two positive thresholds are required")


class CachedSpan(nn.Module):
    """One instance per generation. No state is shared between prompts or CFG branches."""

    def __init__(self, blocks, policy, steps):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.policy = policy
        self.steps = steps
        self.previous = self.residual = None
        self.accumulated = 0.0
        self.age = 0
        self.history = []
        self.eval()

    def forward(self, hidden, **kwargs):
        i = len(self.history) + 1
        if i > self.steps:
            raise RuntimeError("Cache cannot cross a generation boundary")
        cfg = self.policy
        delta = 0.0
        if cfg.interval:
            due = (i - 1) % cfg.interval == 0
        else:
            # Use only the current input and the time modulation of the first block.
            # relative() computes mean absolute differences per CFG branch and takes max.
            current = modulated(self.blocks[0], hidden, kwargs["timestep"])
            if self.previous is not None:
                delta = relative(current, self.previous).item()
                if not math.isfinite(delta):
                    raise FloatingPointError("Invalid cache signal")
                self.accumulated += delta
            self.previous = current
            threshold = cfg.early if i <= self.steps // 2 else cfg.late
            due = self.accumulated >= threshold
        refresh = i in (1, self.steps) or due or self.age >= 3
        self.history.append((refresh, delta, self.accumulated))
        if refresh:
            result = hidden
            for block in self.blocks:
                result = block(result, **kwargs)
            self.residual = result - hidden
            self.accumulated = 0.0
            self.age = 0
            # Avoid an FP16 subtraction/addition round trip on a refresh.
            return result
        self.age += 1
        return hidden + self.residual


@contextmanager
def installed(transformer, policy, steps):
    """Temporarily collapse [start:stop] into a single module. Serialize calls per pipeline."""
    original = transformer.transformer_blocks
    a, b = policy.start, policy.stop
    if len(original) != 28:
        raise ValueError("Expected the unmodified 28-block PixArt XL/2")
    group = CachedSpan(original[a:b], policy, steps)
    transformer.transformer_blocks = nn.ModuleList([*original[:a], group, *original[b:]])
    try:
        yield group
        if len(group.history) != steps:
            raise RuntimeError("Unexpected number of denoiser calls")
    finally:
        transformer.transformer_blocks = original
