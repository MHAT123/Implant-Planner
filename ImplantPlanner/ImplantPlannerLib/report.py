"""Check results shared by every input check.

Each check returns a CheckReport. A report with any ERROR finding stops the
pipeline: the app never plans on input it could not verify.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Level(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class Finding:
    level: Level
    code: str
    message: str


@dataclass
class CheckReport:
    """Findings plus measured facts (voxel size, extents, fingerprint...)."""

    subject: str
    findings: list[Finding] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def info(self, code: str, message: str) -> None:
        self.findings.append(Finding(Level.INFO, code, message))

    def warn(self, code: str, message: str) -> None:
        self.findings.append(Finding(Level.WARNING, code, message))

    def error(self, code: str, message: str) -> None:
        self.findings.append(Finding(Level.ERROR, code, message))

    @property
    def ok(self) -> bool:
        return not any(f.level is Level.ERROR for f in self.findings)

    def codes(self, level: Level | None = None) -> list[str]:
        return [f.code for f in self.findings if level is None or f.level is level]

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "ok": self.ok,
            "findings": [{**asdict(f), "level": f.level.value} for f in self.findings],
            "facts": self.facts,
        }

    def to_text(self) -> str:
        status = "PASSED" if self.ok else "FAILED"
        lines = [f"{self.subject}: {status}"]
        for f in self.findings:
            lines.append(f"  [{f.level.value}] {f.message}")
        return "\n".join(lines)


def dumps(data: Any) -> str:
    """Stable JSON: sorted keys, fixed separators, so identical runs give identical files."""
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, default=str)
