"""Safety checks for the shell installer's destructive paths."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


def _guard_function() -> str:
    text = (ROOT / "install.sh").read_text(encoding="utf-8")
    start = text.index("is_dangerous_dir()")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def _dependency_functions() -> str:
    text = (ROOT / "install.sh").read_text(encoding="utf-8")
    start = text.index('PM=""\n')
    end = text.index("\nensure_system_dependencies\n", start)
    return text[start:end]


def _is_dangerous(path: str, home: Path) -> bool:
    script = (
        "set -u\n"
        + _guard_function()
        + '\nif is_dangerous_dir "$1"; then exit 0; else exit 1; fi\n'
    )
    environment = {
        "HOME": str(home),
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    result = subprocess.run(
        [BASH or "bash", "-c", script, "bash", path],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_installer_refuses_root_home_and_ancestors(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()

    assert _is_dangerous("/", home) is True
    assert _is_dangerous("/tmp", home) is True
    assert _is_dangerous(str(home), home) is True
    assert _is_dangerous(str(home) + "/..", home) is True
    assert _is_dangerous(str(home) + "/../etc", home) is True
    assert _is_dangerous("relative/path", home) is True
    assert _is_dangerous("./relative", home) is True


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_installer_accepts_a_normal_nested_install_root(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()

    assert _is_dangerous(str(home / ".local" / "share" / "sora-agent"), home) is False
    assert _is_dangerous("/opt/sora-agent", home) is False


def test_uninstall_is_guarded_by_install_markers() -> None:
    text = (ROOT / "install.sh").read_text(encoding="utf-8")

    assert "does not look like a SoraAgent install" in text
    assert "managed by sora-agent installer" in text
    assert "refusing to remove" in text


def test_installer_wrappers_quote_their_target() -> None:
    text = (ROOT / "install.sh").read_text(encoding="utf-8")

    assert "printf '%q'" in text
    assert "exec %s" in text


def test_windows_installer_has_equivalent_guards() -> None:
    text = (ROOT / "install.ps1").read_text(encoding="utf-8")

    assert "Assert-SafeDirectory" in text
    assert "does not look like a SoraAgent install" in text
    assert "managed by sora-agent installer" in text
    assert "must not be a drive root" in text


def test_installers_offer_automatic_setup_modes() -> None:
    shell = (ROOT / "install.sh").read_text(encoding="utf-8")
    windows = (ROOT / "install.ps1").read_text(encoding="utf-8")

    assert "--mode" in shell
    assert "--no-setup" in shell
    assert 'setup --mode "$MODE"' in shell
    assert "SORA_MODE" in shell

    assert "--?mode" in windows
    assert "--?no-setup" in windows
    assert "setup --mode $Mode" in windows
    assert "SORA_MODE" in windows


def test_installers_install_missing_prerequisites() -> None:
    shell = (ROOT / "install.sh").read_text(encoding="utf-8")
    windows = (ROOT / "install.ps1").read_text(encoding="utf-8")

    assert "ensure_system_dependencies" in shell
    assert "--no-deps" in shell
    assert "SORA_NO_DEPS" in shell
    for manager in ("apt-get", "dnf", "pacman", "zypper", "apk", "brew"):
        assert manager in shell
    for package in ("python3.14", "python3.13", "python3.12", "python3.11"):
        assert package in shell
    assert "pkg_available" in shell
    assert "list --available" in shell
    assert "install_python_standalone" in shell
    assert "https://astral.sh/uv/install.sh" in shell

    assert "Install-Dependencies" in windows
    assert "NoDeps" in windows
    assert "SORA_NO_DEPS" in windows
    assert "winget" in windows
    assert "ensurepip" in windows
    assert "if ($env:SORA_PYTHON) { return }" in windows


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_dnf_installer_picks_a_versioned_python_when_available(tmp_path: Path) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in (
        "python3.14",
        "python3.13",
        "python3.12",
        "python3.11",
        "python3",
        "python",
    ):
        stub = bindir / name
        stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)

    fake_id = bindir / "id"
    fake_id.write_text("#!/bin/sh\necho 0\n", encoding="utf-8")
    fake_id.chmod(0o755)

    good_python = tmp_path / "good-python"
    good_python.write_text(
        "#!/bin/sh\nif [ \"${1:-}\" = \"-c\" ]; then exit 0; fi\nexit 0\n",
        encoding="utf-8",
    )
    good_python.chmod(0o755)

    calls = tmp_path / "dnf-calls"
    dnf = bindir / "dnf"
    dnf.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$*" >> "$FAKE_DNF_LOG"\n'
        'case "$*" in\n'
        '  *"list --available python3.12"*)\n'
        '    echo "python3.12.aarch64 3.12.5 ol9_appstream"; exit 0 ;;\n'
        '  *"install -y python3.12"*)\n'
        '    cp "$FAKE_GOOD_PYTHON" "$FAKE_DNF_BINDIR/python3.12"; exit 0 ;;\n'
        '  *) echo "No match for argument" >&2; exit 1 ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    dnf.chmod(0o755)

    functions = tmp_path / "functions.sh"
    functions.write_text(_dependency_functions(), encoding="utf-8")
    harness = tmp_path / "harness.sh"
    harness.write_text(
        "set -euo pipefail\n"
        "info() { printf '  %s\\n' \"$*\"; }\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        "die() { printf 'error: %s\\n' \"$*\" >&2; exit 1; }\n"
        '. "$1/functions.sh"\n'
        'PM="dnf"\n'
        "install_python_from_pm\n"
        "find_python_command\n",
        encoding="utf-8",
    )
    environment = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "FAKE_DNF_LOG": str(calls),
        "FAKE_GOOD_PYTHON": str(good_python),
        "FAKE_DNF_BINDIR": str(bindir),
    }
    result = subprocess.run(
        [BASH or "bash", str(harness), str(tmp_path)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(bindir / "python3.12")
    log = calls.read_text(encoding="utf-8").splitlines()
    assert "install -y python3.12" in log
    assert not any(line.strip() == "install -y python3" for line in log)
