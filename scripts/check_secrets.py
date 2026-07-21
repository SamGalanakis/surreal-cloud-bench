#!/usr/bin/env python3
"""Fail when tracked files resemble credentials or private Cloud endpoints."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALLOW_FILES = {".env.example", "scripts/check_secrets.py"}
PATTERNS = {
    "JWT/token": re.compile(r"\beyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{8,}\b"),
    "credential assignment": re.compile(
        r"(?im)^\s*(?:token|api[_-]?key|password|secret)\s*[:=]\s*[\"']?"
        r"(?!replace-me|example|unset|none|null)[A-Za-z0-9_./+=-]{16,}"
    ),
    "Cloud instance hostname": re.compile(
        r"https?://(?!api\.surrealdb\.com|app\.surrealdb\.com|surrealdb\.com)"
        r"[A-Za-z0-9-]{12,}\.(?:surreal\.cloud|aws\.surrealdb\.com)\b",
    ),
}


def tracked_files() -> list[Path]:
    output = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True,
    ).stdout
    return [ROOT / value.decode() for value in output.split(b"\0") if value]


def main() -> None:
    findings: list[str] = []
    for path in tracked_files():
        relative = str(path.relative_to(ROOT))
        if relative in ALLOW_FILES or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                findings.append(f"{relative}: {label}")
    if findings:
        raise SystemExit("possible secret material in tracked files:\n" + "\n".join(findings))


if __name__ == "__main__":
    main()
