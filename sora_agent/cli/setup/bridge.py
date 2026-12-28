"""SoraDesk bridge discovery, installation, and startup helpers."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .. import prompts, ui
from ._compat import package as _pkg

SORADESK_BRIDGE_VERSION = "0.3.6"


_SORADESK_GIT = (
    "git+https://github.com/Mochi-Sora/SoraDesk@v{version}#subdirectory=bridge"
)


_SORADESK_ARCHIVE = (
    "https://github.com/Mochi-Sora/SoraDesk/archive/refs/tags/v{version}.tar.gz"
)


def _desktop_bridge_command() -> list[str] | None:
    """Find an installed SoraDesk bridge command, if there is one."""
    name = "sora-desktop.exe" if os.name == "nt" else "sora-desktop"
    candidates: list[str] = []
    configured_bin = os.getenv("SORA_BIN_DIR", "").strip()
    if configured_bin:
        candidates.append(str(Path(configured_bin) / name))
    found = shutil.which(name)
    if found:
        candidates.append(found)
    local = Path(sys.executable).with_name(name)
    if local.exists():
        candidates.append(str(local))
    home = Path.home()
    candidates.extend(
        [
            str(home / ".local" / "bin" / name),
            str(home / ".local" / "share" / "sora-agent" / "venv" / "bin" / name),
            str(home / ".sora_agent" / "venv" / "bin" / name),
        ]
    )
    for candidate in dict.fromkeys(candidates):
        if Path(candidate).exists():
            return [candidate]
    try:
        importlib.import_module("sora_desktop")
    except ImportError:
        return None
    return [sys.executable, "-m", "sora_desktop"]


def _bridge_version() -> str | None:
    """Return the version of the bridge command that will actually run."""
    command = _pkg()._desktop_bridge_command()
    if command is not None:
        try:
            result = subprocess.run(
                [*command, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            result = None
        if result is not None and result.returncode == 0:
            output = (result.stdout or result.stderr or "").strip()
            for token in reversed(output.split()):
                candidate = token.strip().lstrip("vV")
                parts = candidate.split(".")
                if (
                    len(parts) >= 2
                    and parts[0].isdigit()
                    and parts[1].isdigit()
                ):
                    return candidate
    return _bridge_module_version() or _bridge_metadata_version()


def _bridge_metadata_version() -> str | None:
    try:
        from importlib.metadata import version as dist_version

        return dist_version("sora-desktop")
    except Exception:  # noqa: BLE001 - metadata may be missing or stale
        return None


def _bridge_module_version() -> str | None:
    try:
        module = importlib.import_module("sora_desktop")
    except ImportError:
        return None
    return str(getattr(module, "__version__", "")) or None


def _bridge_running() -> bool:
    if os.name == "nt":
        # os.kill(pid, 0) terminates processes on Windows; skip the probe there.
        return False
    state = Path.home() / ".sora_agent" / "run" / "desktop.json"
    try:
        data = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    pid = data.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _bridge_status_label() -> str:
    version = _pkg()._bridge_version()
    if version is None or _pkg()._desktop_bridge_command() is None:
        return "not installed"
    return f"{version} · running" if _pkg()._bridge_running() else f"{version} · stopped"


def _pip_install(specs: list[str], *, timeout: int = 600) -> bool:
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        "--disable-pip-version-check",
        "--upgrade",
        *specs,
    ]
    try:
        with ui.console.status("Installing the SoraDesk bridge..."):
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        ui.warning(f"pip could not run: {exc}")
        return False
    if result.returncode == 0:
        return True
    lines = (result.stderr or result.stdout or "").strip().splitlines()
    ui.warning("The SoraDesk bridge install failed.")
    for line in lines[-6:]:
        ui.info(line)
    return False


def _install_bridge_archive(version: str) -> bool:
    import tarfile
    import tempfile

    url = _SORADESK_ARCHIVE.format(version=version)
    try:
        with tempfile.TemporaryDirectory(prefix="sora-bridge-") as tmp:
            archive = Path(tmp) / "soradesk.tar.gz"
            with ui.console.status("Downloading the SoraDesk bridge archive..."):
                urllib.request.urlretrieve(url, archive)
            with tarfile.open(archive, "r:gz") as tar:
                try:
                    tar.extractall(tmp, filter="data")
                except TypeError:  # Python < 3.12
                    tar.extractall(tmp)
            bridge = Path(tmp) / f"SoraDesk-{version}" / "bridge"
            if not bridge.is_dir():
                ui.warning(f"The archive did not contain {bridge}.")
                return False
            return _pip_install([str(bridge)])
    except (OSError, urllib.error.URLError, tarfile.TarError) as exc:
        ui.warning(f"Could not download the SoraDesk bridge archive: {exc}")
        return False


def _link_desktop_command() -> None:
    name = "sora-desktop.exe" if os.name == "nt" else "sora-desktop"
    script = Path(sys.executable).with_name(name)
    if not script.exists():
        return
    configured_bin = os.getenv("SORA_BIN_DIR", "").strip()
    bin_dir = Path(configured_bin) if configured_bin else Path.home() / ".local" / "bin"
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            wrapper = bin_dir / "sora-desktop.cmd"
            wrapper.write_text(
                f'@echo off\r\nrem managed by sora-agent installer\r\n"{script}" %*\r\n',
                encoding="utf-8",
            )
        else:
            wrapper = bin_dir / "sora-desktop"
            wrapper.write_text(
                f'#!/usr/bin/env sh\n# managed by sora-agent installer\nexec "{script}" "$@"\n',
                encoding="utf-8",
            )
            wrapper.chmod(0o755)
    except OSError as exc:
        ui.info(f"Could not link sora-desktop into {bin_dir}: {exc}")


def _stop_desktop_bridge(command: list[str]) -> None:
    try:
        subprocess.run(
            [*command, "stop"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        ui.info(f"Could not stop the running bridge first: {exc}")


def _install_desktop_bridge(version: str = SORADESK_BRIDGE_VERSION) -> bool:
    ui.info(f"Installing sora-desktop {version} into this environment...")
    if _pip_install([_SORADESK_GIT.format(version=version)]):
        _link_desktop_command()
        return True
    ui.info("Git install failed; trying the release archive instead.")
    if _install_bridge_archive(version):
        _link_desktop_command()
        return True
    return False


def _configure_desktop_bridge() -> None:
    """Offer the SoraDesk bridge in both setup paths."""
    ui.section(
        "SoraDesk bridge",
        "The desktop client needs a local bridge. It runs beside SoraAgent and is "
        "independent of the chat channel you chose.",
    )
    command = _pkg()._desktop_bridge_command()
    version = _pkg()._bridge_version()
    ui.info(f"Current bridge: {_bridge_status_label()}")
    override = os.getenv("SORA_BRIDGE", "").strip().lower()
    if override in {"skip", "none", "no", "off"}:
        ui.info("SoraDesk bridge setup skipped (SORA_BRIDGE).")
        return
    if override in {"start", "run"}:
        _pkg()._start_desktop_bridge()
        return
    if override in {"install", "yes", "on", "true"}:
        if command is not None and _pkg()._bridge_running():
            _stop_desktop_bridge(command)
        if _pkg()._install_desktop_bridge():
            _pkg()._start_desktop_bridge()
        return
    choices: list[tuple[str, str]]
    if command is not None and version == SORADESK_BRIDGE_VERSION:
        choices = [
            ("[S] Start the installed bridge", "start"),
            (f"[U] Reinstall bridge {SORADESK_BRIDGE_VERSION}", "install"),
            ("[K] Skip for now", "skip"),
        ]
        default = "start"
    elif command is not None:
        choices = [
            (
                f"[U] Upgrade the bridge to {SORADESK_BRIDGE_VERSION} and start it",
                "install",
            ),
            ("[S] Start the installed bridge anyway", "start"),
            ("[K] Skip for now", "skip"),
        ]
        default = "install"
    else:
        choices = [
            (
                f"[I] Install bridge {SORADESK_BRIDGE_VERSION} and start it",
                "install",
            ),
            ("[K] Skip for now", "skip"),
        ]
        default = "install"
    choice = prompts.select(
        "Set up the SoraDesk desktop bridge?", choices, default=default
    )
    if choice == "skip":
        return
    if choice == "install":
        if command is not None and _pkg()._bridge_running():
            _stop_desktop_bridge(command)
        if not _pkg()._install_desktop_bridge():
            return
    _pkg()._start_desktop_bridge()
