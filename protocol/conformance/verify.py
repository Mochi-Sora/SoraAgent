#!/usr/bin/env python3
"""Verify generated types and cross-language conformance checks.

Runs the codegen check, then TypeScript and Rust conformance checks when the
toolchains are available. Missing toolchains are reported and skipped.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFORMANCE = ROOT / "protocol" / "conformance"
GENERATED = ROOT / "protocol" / "generated"


def find_tsc() -> list[str] | None:
    configured = os.environ.get("SORA_TSC")
    if configured and Path(configured).exists():
        return [configured]
    found = shutil.which("tsc")
    if found:
        return [found]
    candidate = ROOT.parent / "SoraDesk" / "node_modules" / ".bin" / "tsc"
    if candidate.exists():
        return [str(candidate)]
    return None


def run(command: list[str]) -> None:
    print("+ " + " ".join(command))
    subprocess.run(command, check=True)


def main() -> int:
    run([sys.executable, str(ROOT / "protocol" / "codegen" / "generate.py"), "--check"])

    tsc = find_tsc()
    if tsc is None:
        print("skip: tsc not found (set SORA_TSC)")
    else:
        run(
            tsc
            + [
                "--noEmit",
                "--strict",
                "--target",
                "ES2020",
                "--module",
                "commonjs",
                "--resolveJsonModule",
                "--esModuleInterop",
                str(CONFORMANCE / "typescript" / "conformance.ts"),
            ]
        )

    rustc = shutil.which("rustc")
    if rustc is None:
        print("skip: rustc not found")
    else:
        output = GENERATED / "conformance.rmeta"
        try:
            run(
                [
                    rustc,
                    "--edition",
                    "2021",
                    "--emit=metadata",
                    "-o",
                    str(output),
                    str(CONFORMANCE / "rust" / "conformance.rs"),
                ]
            )
        finally:
            output.unlink(missing_ok=True)

    print("conformance: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
