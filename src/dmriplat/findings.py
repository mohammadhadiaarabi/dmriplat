"""A single, uniform way for every check to report what it found."""

from __future__ import annotations

from dataclasses import dataclass, asdict

LEVELS = ("error", "warning", "info")


@dataclass
class Finding:
    level: str  # "error" stops processing, "warning" needs attention, "info" is context
    code: str  # stable machine-readable identifier, e.g. "bvec_count_mismatch"
    message: str  # plain-language explanation for the user

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"unknown finding level {self.level!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return f"[{self.level.upper()}] {self.message}"
