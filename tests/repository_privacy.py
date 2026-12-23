"""Reject machine-specific absolute paths in shareable project files."""

from pathlib import Path
import os
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".codex", ".agents", "build", "runs", "vendor", "__pycache__", ".runtime"}
ABSOLUTE_PATH = re.compile(r"(?i)(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]+|/(?:home|Users|mnt|root)/|\\\\[A-Za-z0-9_.-]+[\\/])")


def main():
    findings = []
    for directory, subdirectories, files in os.walk(ROOT, followlinks=False):
        subdirectories[:] = [name for name in subdirectories if name not in SKIP]
        for name in files:
            path = Path(directory) / name
            relative = path.relative_to(ROOT)
            try:
                if path.stat().st_size > 5_000_000:
                    continue
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if ABSOLUTE_PATH.search(line):
                    findings.append(f"{relative}:{number}")
    if findings:
        print("Machine-specific absolute paths found in:", file=sys.stderr)
        print("\n".join(findings), file=sys.stderr)
        return 1
    print("No machine-specific absolute paths found in project files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
