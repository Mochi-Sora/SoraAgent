#!/usr/bin/env python3
"""Verify release metadata stays in sync across SoraAgent files.

Checks:
- pyproject.toml project.version == sora_agent.__version__
- README install URLs reference the same version tag
- CHANGELOG.md's newest released heading matches
- docs/protocol/v2.md header and docs/protocol/README.md agree on the spec revision
- SORADESK_BRIDGE_VERSION in sora_agent/cli/setup/bridge.py is valid semver
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
INSTALL_URL = re.compile(
    r"raw\.githubusercontent\.com/Mochi-Sora/SoraAgent/([^/\s\"')]+)/install\.(?:sh|ps1)"
)
CHANGELOG_HEADING = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)
VERSION_ASSIGN = re.compile(r'^__version__\s*=\s*"([^"]+)"', re.MULTILINE)
BRIDGE_VERSION = re.compile(
    r'^SORADESK_BRIDGE_VERSION\s*=\s*"([^"]+)"', re.MULTILINE
)
SPEC_VERSION_ROW = re.compile(
    r"^\|\s*Version\s*\|\s*([0-9.]+)\s*\|", re.MULTILINE
)
SPEC_STATUS_ROW = re.compile(
    r"^\|\s*Status\s*\|\s*([0-9.]+)\b", re.MULTILINE
)
SPEC_README = re.compile(r"v2\.md.*?\(([0-9]+\.[0-9]+\.[0-9]+)")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check() -> list[str]:
    errors: list[str] = []

    pyproject = tomllib.loads(_read(ROOT / "pyproject.toml"))
    package_version = str(pyproject.get("project", {}).get("version", "")).strip()

    init_text = _read(ROOT / "sora_agent" / "__init__.py")
    match = VERSION_ASSIGN.search(init_text)
    init_version = match.group(1) if match else ""
    if not package_version:
        errors.append("pyproject.toml is missing project.version")
    if init_version != package_version:
        errors.append(
            f"sora_agent/__init__.py __version__ ({init_version or 'missing'}) "
            f"does not match pyproject.toml ({package_version or 'missing'})"
        )

    readme = _read(ROOT / "README.md")
    tags = INSTALL_URL.findall(readme)
    if not tags:
        errors.append("README.md has no install.sh/install.ps1 install URLs")
    expected_tag = f"v{package_version}"
    for tag in sorted(set(tags)):
        if tag not in {expected_tag, "main"}:
            errors.append(
                f"README.md install URL tag {tag!r} does not match {expected_tag!r}"
            )
    if tags and "main" not in tags and expected_tag not in tags:
        errors.append(f"README.md install URLs do not reference {expected_tag}")

    changelog = _read(ROOT / "CHANGELOG.md")
    released = [
        heading
        for heading in CHANGELOG_HEADING.findall(changelog)
        if heading.lower() != "unreleased"
    ]
    if not released:
        errors.append("CHANGELOG.md has no version headings")
    elif released[0] != package_version:
        errors.append(
            f"CHANGELOG.md newest release heading ({released[0]}) does not match "
            f"pyproject.toml ({package_version})"
        )

    spec = _read(ROOT / "docs" / "protocol" / "v2.md")
    spec_version = SPEC_VERSION_ROW.search(spec)
    status_version = SPEC_STATUS_ROW.search(spec)
    spec_release = spec_version.group(1) if spec_version else ""
    if not spec_release:
        errors.append("docs/protocol/v2.md is missing a | Version | row")
    elif not SEMVER.match(spec_release):
        errors.append(
            f"docs/protocol/v2.md Version is not semver: {spec_release!r}"
        )
    if status_version is None or status_version.group(1) != spec_release:
        errors.append(
            "docs/protocol/v2.md Status row does not start with the Version value"
        )

    protocol_readme = _read(ROOT / "docs" / "protocol" / "README.md")
    readme_spec = SPEC_README.search(protocol_readme)
    if readme_spec is None:
        errors.append("docs/protocol/README.md does not state a spec revision")
    elif readme_spec.group(1) != spec_release:
        errors.append(
            f"docs/protocol/README.md spec revision ({readme_spec.group(1)}) does "
            f"not match docs/protocol/v2.md ({spec_release})"
        )

    setup = _read(ROOT / "sora_agent" / "cli" / "setup" / "bridge.py")
    bridge = BRIDGE_VERSION.search(setup)
    bridge_version = bridge.group(1) if bridge else ""
    if not SEMVER.match(bridge_version):
        errors.append(
            f"SORADESK_BRIDGE_VERSION is missing or not semver: {bridge_version!r}"
        )

    print(f"sora-agent: {package_version}")
    print(f"protocol spec: {spec_release}")
    print(f"sora-desktop bridge: {bridge_version}")
    return errors


def main() -> int:
    errors = check()
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    print("check_versions: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
