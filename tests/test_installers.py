"""Safety checks for the shell installer's destructive paths."""

from __future__ import annotations

import re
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
    assert "https://astral.sh/uv/install.sh" not in shell
    assert "https://github.com/astral-sh/uv/releases/download/" in shell
    assert "uv_expected_sha256" in shell
    assert "UV_SHA256_X86_64_LINUX_GNU" in shell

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
        '  "-q list --available python3.12")\n'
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


def _shell_function(name: str) -> str:
    text = (ROOT / "install.sh").read_text(encoding="utf-8")
    start = text.index(f"{name}() {{")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_standalone_python_download_is_checksum_verified(tmp_path: Path) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _write_stub(
        bindir / "uname",
        "#!/bin/sh\n"
        'case "${1:-}" in\n'
        "  -s) echo Linux ;;\n"
        "  -m) echo x86_64 ;;\n"
        "  *) echo Linux ;;\n"
        "esac\n",
    )
    _write_stub(bindir / "ldd", '#!/bin/sh\necho "ldd (GNU libc) 2.39"\n')

    functions = tmp_path / "functions.sh"
    functions.write_text(_dependency_functions(), encoding="utf-8")
    install_dir = tmp_path / "install"
    harness = tmp_path / "harness.sh"
    harness.write_text(
        "set -euo pipefail\n"
        "info() { printf '  %s\\n' \"$*\"; }\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        "die() { printf 'error: %s\\n' \"$*\" >&2; exit 1; }\n"
        '. "$1/functions.sh"\n'
        "download() { printf 'not-a-uv-archive' > \"$2\"; return 0; }\n"
        'INSTALL_DIR="$2"\n'
        'PYTHON_BIN=""\n'
        'if install_python_standalone; then printf "ok\\n"; else printf "failed\\n"; fi\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [BASH or "bash", str(harness), str(tmp_path), str(install_dir)],
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "failed"
    assert "checksum mismatch" in result.stderr
    assert not (install_dir / "uv" / "uv").exists()


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_standalone_python_download_unpacks_verified_uv(tmp_path: Path) -> None:
    import hashlib
    import tarfile

    bindir = tmp_path / "bin"
    bindir.mkdir()
    _write_stub(
        bindir / "uname",
        "#!/bin/sh\n"
        'case "${1:-}" in\n'
        "  -s) echo Linux ;;\n"
        "  -m) echo x86_64 ;;\n"
        "  *) echo Linux ;;\n"
        "esac\n",
    )
    _write_stub(bindir / "ldd", '#!/bin/sh\necho "ldd (GNU libc) 2.39"\n')

    fake_python = tmp_path / "fake-python"
    _write_stub(fake_python, "#!/bin/sh\nexit 0\n")
    target = "uv-x86_64-unknown-linux-gnu"
    uv_source = tmp_path / "uv-stub"
    _write_stub(
        uv_source,
        "#!/bin/sh\n"
        'if [ "${1:-}" = "python" ] && [ "${2:-}" = "install" ]; then exit 0; fi\n'
        'if [ "${1:-}" = "python" ] && [ "${2:-}" = "find" ]; then\n'
        "  printf '%s\\n' \"$FAKE_UV_PYTHON\"\n"
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
    )
    archive = tmp_path / "uv-archive.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(uv_source, arcname=f"{target}/uv")
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()

    functions = tmp_path / "functions.sh"
    functions.write_text(_dependency_functions(), encoding="utf-8")
    install_dir = tmp_path / "install"
    harness = tmp_path / "harness.sh"
    harness.write_text(
        "set -euo pipefail\n"
        "info() { printf '  %s\\n' \"$*\"; }\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        "die() { printf 'error: %s\\n' \"$*\" >&2; exit 1; }\n"
        '. "$1/functions.sh"\n'
        'download() { cp "$FAKE_UV_ARCHIVE" "$2"; return 0; }\n'
        'uv_expected_sha256() { printf "%s\\n" "$FAKE_UV_SHA"; }\n'
        'INSTALL_DIR="$2"\n'
        'PYTHON_BIN=""\n'
        'if install_python_standalone; then printf "%s\\n" "$PYTHON_BIN"; else printf "failed\\n"; fi\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [BASH or "bash", str(harness), str(tmp_path), str(install_dir)],
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "FAKE_UV_ARCHIVE": str(archive),
            "FAKE_UV_SHA": archive_sha,
            "FAKE_UV_PYTHON": str(fake_python),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(fake_python)
    assert (install_dir / "uv" / "uv").is_file()
    assert (install_dir / ".sora-agent-runtime").is_file()


def _write_stub(path: Path, body: str = "#!/bin/sh\nexit 1\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _write_failing_python_stubs(bindir: Path) -> None:
    for name in (
        "python3.14",
        "python3.13",
        "python3.12",
        "python3.11",
        "python3",
        "python",
    ):
        _write_stub(bindir / name, "#!/bin/sh\nexit 1\n")


def _run_shell(
    tmp_path: Path,
    script: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "harness.sh"
    path.write_text(script, encoding="utf-8")
    environment = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
    }
    if env:
        environment.update(env)
    return subprocess.run(
        [BASH or "bash", str(path)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_find_python_reuses_existing_venv(tmp_path: Path) -> None:
    install = tmp_path / "install"
    venv_dir = install / "venv"
    venv_python = venv_dir / "bin" / "python"
    _write_stub(venv_python, "#!/bin/sh\nexit 0\n")
    bindir = tmp_path / "bin"
    _write_failing_python_stubs(bindir)

    script = (
        "set -u\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        "die() { printf 'error: %s\\n' \"$*\" >&2; exit 1; }\n"
        + _shell_function("find_python")
        + "\nfind_python\nprintf '%s\\n' \"$PYTHON_BIN\"\n"
    )
    result = _run_shell(
        tmp_path,
        script,
        {
            "PATH": str(bindir),
            "INSTALL_DIR": str(install),
            "VENV_DIR": str(venv_dir),
            "VENV_PY": str(venv_python),
            "PYTHON_BIN": "",
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(venv_python)


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_find_python_reuses_managed_standalone_python(tmp_path: Path) -> None:
    install = tmp_path / "install"
    standalone_python = (
        install / "python" / "cpython-3.12.5" / "bin" / "python3.12"
    )
    _write_stub(standalone_python, "#!/bin/sh\nexit 0\n")
    bindir = tmp_path / "bin"
    _write_failing_python_stubs(bindir)

    script = (
        "set -u\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        "die() { printf 'error: %s\\n' \"$*\" >&2; exit 1; }\n"
        + _shell_function("find_python")
        + "\nfind_python\nprintf '%s\\n' \"$PYTHON_BIN\"\n"
    )
    result = _run_shell(
        tmp_path,
        script,
        {
            "PATH": str(bindir),
            "INSTALL_DIR": str(install),
            "VENV_DIR": str(install / "venv"),
            "VENV_PY": str(install / "venv" / "bin" / "python"),
            "PYTHON_BIN": "",
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(standalone_python)


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_strip_path_block_does_not_truncate_rc_without_end_marker(
    tmp_path: Path,
) -> None:
    script = (
        "set -u\n"
        + _shell_function("strip_path_block")
        + '\nstrip_path_block "$RC_FILE"\n'
    )

    rc_file = tmp_path / "rc-complete"
    rc_file.write_text(
        "export A=1\n"
        "# >>> sora-agent >>>\n"
        'export PATH="/managed/bin:$PATH"\n'
        "# <<< sora-agent <<<\n"
        "export B=2\n",
        encoding="utf-8",
    )
    result = _run_shell(tmp_path, script, {"RC_FILE": str(rc_file)})
    assert result.returncode == 0, result.stderr
    assert rc_file.read_text(encoding="utf-8") == "export A=1\nexport B=2\n"

    orphan = tmp_path / "rc-orphan"
    original = (
        "export A=1\n"
        "# >>> sora-agent >>>\n"
        'export PATH="/managed/bin:$PATH"\n'
        "export B=2\n"
    )
    orphan.write_text(original, encoding="utf-8")
    result = _run_shell(tmp_path, script, {"RC_FILE": str(orphan)})
    assert result.returncode == 0, result.stderr
    assert orphan.read_text(encoding="utf-8") == original

    end_only = tmp_path / "rc-end-only"
    end_only_text = "export A=1\n# <<< sora-agent <<<\nexport B=2\n"
    end_only.write_text(end_only_text, encoding="utf-8")
    result = _run_shell(tmp_path, script, {"RC_FILE": str(end_only)})
    assert result.returncode == 0, result.stderr
    assert end_only.read_text(encoding="utf-8") == end_only_text


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_uninstall_accepts_runtime_marker_for_partial_install(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    install = tmp_path / "install"
    (install / "uv").mkdir(parents=True)
    (install / "uv" / "uv").write_text("", encoding="utf-8")
    (install / "python" / "cpython-3.12.5" / "bin").mkdir(parents=True)
    (install / ".sora-agent-runtime").write_text("", encoding="utf-8")

    script = (
        "set -u\n"
        "info() { printf '  %s\\n' \"$*\"; }\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        "die() { printf 'error: %s\\n' \"$*\" >&2; exit 1; }\n"
        + "\n".join(
            _shell_function(name)
            for name in (
                "strip_path_block",
                "wrapper_is_managed",
                "remove_wrapper_file",
                "remove_wrappers",
                "uninstall",
            )
        )
        + "\nuninstall\n"
    )
    env = {
        "HOME": str(home),
        "BIN_DIR": str(bin_dir),
        "INSTALL_DIR": str(install),
        "PURGE": "0",
    }
    result = _run_shell(tmp_path, script, env)
    assert result.returncode == 0, result.stderr
    assert str(install) in result.stdout
    assert not install.exists()

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep", encoding="utf-8")
    env["INSTALL_DIR"] = str(unrelated)
    result = _run_shell(tmp_path, script, env)
    assert result.returncode == 0, result.stderr
    assert unrelated.exists()
    assert "refusing to remove" in result.stderr


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_wrapper_overwrite_protection_backs_up_unmanaged_wrappers(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    install = tmp_path / "install"
    user_wrapper = bin_dir / "sora"
    user_wrapper.write_text("#!/bin/sh\necho user\n", encoding="utf-8")

    script = (
        "set -u\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        "die() { printf 'error: %s\\n' \"$*\" >&2; exit 1; }\n"
        + _shell_function("wrapper_is_managed")
        + "\n"
        + _shell_function("guard_wrapper_target")
        + '\nguard_wrapper_target "$TARGET" "$NAME"\n'
    )
    env = {
        "BIN_DIR": str(bin_dir),
        "INSTALL_DIR": str(install),
        "TARGET": str(user_wrapper),
        "NAME": "sora",
    }
    result = _run_shell(tmp_path, script, env)
    assert result.returncode == 0, result.stderr
    assert not user_wrapper.exists()
    backup = bin_dir / "sora.sora-agent-backup"
    assert backup.read_text(encoding="utf-8") == "#!/bin/sh\necho user\n"
    assert "backing up existing" in result.stderr

    managed = bin_dir / "sora-gateway"
    managed.write_text(
        "#!/bin/sh\n# managed by sora-agent installer\nexec /venv/bin/sora-gateway\n",
        encoding="utf-8",
    )
    env.update({"TARGET": str(managed), "NAME": "sora-gateway"})
    result = _run_shell(tmp_path, script, env)
    assert result.returncode == 0, result.stderr
    assert managed.exists()
    assert not (bin_dir / "sora-gateway.sora-agent-backup").exists()

    collision = bin_dir / "sora-memory"
    collision.write_text("custom memory wrapper\n", encoding="utf-8")
    existing_backup = bin_dir / "sora-memory.sora-agent-backup"
    existing_backup.write_text("previous backup\n", encoding="utf-8")
    env.update({"TARGET": str(collision), "NAME": "sora-memory"})
    result = _run_shell(tmp_path, script, env)
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert collision.read_text(encoding="utf-8") == "custom memory wrapper\n"
    assert existing_backup.read_text(encoding="utf-8") == "previous backup\n"


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_uninstall_removes_marked_and_setup_desktop_wrappers(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    install = tmp_path / "install"
    (bin_dir / "sora").write_text(
        "#!/bin/sh\n# managed by sora-agent installer\nexec /venv/bin/sora\n",
        encoding="utf-8",
    )
    (bin_dir / "sora-desktop").write_text(
        "#!/bin/sh\n# managed by sora-agent installer\nexec /venv/bin/sora-desktop\n",
        encoding="utf-8",
    )
    local_bin = home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    setup_wrapper = local_bin / "sora-desktop"
    setup_wrapper.write_text(
        f'#!/usr/bin/env sh\nexec "{install}/venv/bin/sora-desktop" "$@"\n',
        encoding="utf-8",
    )

    script = (
        "set -u\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        + _shell_function("wrapper_is_managed")
        + "\n"
        + _shell_function("remove_wrapper_file")
        + "\n"
        + _shell_function("remove_wrappers")
        + "\nremove_wrappers\n"
    )
    result = _run_shell(
        tmp_path,
        script,
        {
            "HOME": str(home),
            "BIN_DIR": str(bin_dir),
            "INSTALL_DIR": str(install),
        },
    )
    assert result.returncode == 0, result.stderr
    assert not (bin_dir / "sora").exists()
    assert not (bin_dir / "sora-desktop").exists()
    assert not setup_wrapper.exists()
    assert result.stderr == ""


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_uninstall_leaves_unmanaged_desktop_wrapper(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    install = tmp_path / "install"
    local_bin = home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    unmanaged = local_bin / "sora-desktop"
    unmanaged.write_text("#!/bin/sh\necho custom\n", encoding="utf-8")

    script = (
        "set -u\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        + _shell_function("wrapper_is_managed")
        + "\n"
        + _shell_function("remove_wrapper_file")
        + "\n"
        + _shell_function("remove_wrappers")
        + "\nremove_wrappers\n"
    )
    result = _run_shell(
        tmp_path,
        script,
        {
            "HOME": str(home),
            "BIN_DIR": str(bin_dir),
            "INSTALL_DIR": str(install),
        },
    )
    assert result.returncode == 0, result.stderr
    assert unmanaged.read_text(encoding="utf-8") == "#!/bin/sh\necho custom\n"
    assert "leaving" in result.stderr


def _run_dnf_scenario(
    tmp_path: Path, available: set[str]
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _write_failing_python_stubs(bindir)
    _write_stub(bindir / "id", "#!/bin/sh\necho 0\n")
    good_python = tmp_path / "good-python"
    _write_stub(
        good_python,
        "#!/bin/sh\nif [ \"${1:-}\" = \"-c\" ]; then exit 0; fi\nexit 0\n",
    )
    calls = tmp_path / "dnf-calls"
    branches = "".join(
        f'  "-q list --available {pkg}")\n'
        f'    echo "{pkg}.aarch64 1.0 ol9_appstream"; exit 0 ;;\n'
        for pkg in sorted(available)
    )
    dnf = bindir / "dnf"
    dnf.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$*" >> "$FAKE_DNF_LOG"\n'
        'case "$*" in\n'
        + branches
        + '  *"install -y "*) cp "$FAKE_GOOD_PYTHON" "$FAKE_DNF_BINDIR/$3"; exit 0 ;;\n'
        + '  *) echo "No match for argument" >&2; exit 1 ;;\n'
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
        "if install_python_from_pm; then printf 'installed\\n'; else printf 'fallback\\n'; fi\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [BASH or "bash", str(harness), str(tmp_path)],
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "FAKE_DNF_LOG": str(calls),
            "FAKE_GOOD_PYTHON": str(good_python),
            "FAKE_DNF_BINDIR": str(bindir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    log = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return result, log


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_dnf_installs_versioned_pip_and_venv_packages(tmp_path: Path) -> None:
    result, log = _run_dnf_scenario(
        tmp_path, {"python3.12", "python3.12-venv", "python3.12-pip"}
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "installed"
    assert "install -y python3.12 python3.12-venv python3.12-pip" in log


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_dnf_installs_pip_package_when_available(tmp_path: Path) -> None:
    result, log = _run_dnf_scenario(tmp_path, {"python3.12", "python3.12-pip"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "installed"
    assert "install -y python3.12 python3.12-pip" in log


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_dnf_installs_venv_package_when_pip_is_absent(tmp_path: Path) -> None:
    result, log = _run_dnf_scenario(tmp_path, {"python3.12", "python3.12-venv"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "installed"
    assert "install -y python3.12 python3.12-venv" in log


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_dnf_falls_back_when_no_versioned_python_is_available(
    tmp_path: Path,
) -> None:
    result, log = _run_dnf_scenario(tmp_path, set())
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "fallback"
    assert not any(line.startswith("install ") for line in log)


@pytest.mark.skipif(BASH is None, reason="bash is not available")
def test_verify_installation_skips_cli_probe_for_core_only(tmp_path: Path) -> None:
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    _write_stub(venv_bin / "sora", "#!/bin/sh\nexit 1\n")
    _write_stub(venv_bin / "sora-gateway", "#!/bin/sh\nexit 0\n")
    _write_stub(venv_bin / "sora-memory", "#!/bin/sh\nexit 0\n")

    script = (
        "set -u\n"
        "warn() { printf 'warning: %s\\n' \"$*\" >&2; }\n"
        + _shell_function("extras_has_cli")
        + "\n"
        + _shell_function("verify_installation")
        + "\nverify_installation\n"
    )
    env = {
        "VENV_DIR": str(tmp_path / "venv"),
        "EXTRAS": "none",
    }
    result = _run_shell(tmp_path, script, env)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""

    env["EXTRAS"] = "openai, cli, memory"
    result = _run_shell(tmp_path, script, env)
    assert result.returncode == 0, result.stderr
    assert "sora did not start correctly" in result.stderr


def _ps_option_cases() -> list[tuple[str, str]]:
    text = (ROOT / "install.ps1").read_text(encoding="utf-8")
    start = text.index("switch -Regex ($option) {")
    end = text.index("default {", start)
    lines = text[start:end].splitlines()
    cases: list[tuple[str, str]] = []
    pattern_re = re.compile(r"^\s*'([^']+)'\s*\{\s*(.*)$")
    index = 1
    while index < len(lines):
        match = pattern_re.match(lines[index])
        if not match:
            index += 1
            continue
        pattern = match.group(1)
        rest = match.group(2).strip()
        parts: list[str] = []
        if rest.endswith("}"):
            parts.append(rest[:-1].strip())
            index += 1
        else:
            if rest:
                parts.append(rest)
            index += 1
            while index < len(lines) and lines[index].strip() != "}":
                parts.append(lines[index].strip())
                index += 1
            index += 1
        cases.append((pattern, "\n".join(parts)))
    return cases


def _ps_resolve_option(option: str) -> str | None:
    for pattern, body in _ps_option_cases():
        if re.match(pattern, option, re.IGNORECASE):
            return body
    return None


def test_windows_switch_parser_accepts_camelcase_and_hyphenated_aliases() -> None:
    expected = {
        "$NoSetup = $true": [
            "-NoSetup",
            "-no-setup",
            "--no-setup",
            "-nosetup",
            "--NoSetup",
        ],
        '$Bridge = "install"': [
            "-WithBridge",
            "-with-bridge",
            "--with-bridge",
            "-withbridge",
        ],
        '$Bridge = "skip"': ["-NoBridge", "-no-bridge", "--no-bridge"],
        "$InstallDeps = $false": [
            "-NoDeps",
            "-no-deps",
            "--no-deps",
            "-nodeps",
        ],
    }
    for fragment, options in expected.items():
        for option in options:
            body = _ps_resolve_option(option)
            assert body is not None, f"{option} was rejected by install.ps1"
            assert fragment in body, f"{option} mapped to {body!r}"


def test_windows_switch_parser_maps_every_documented_option() -> None:
    expected = {
        "-Version": "$Version = Get-OptionValue",
        "-Extras": "$Extras = Get-OptionValue",
        "-Mode": "$Mode = Get-OptionValue",
        "-Source": "$Source = Get-OptionValue",
        "-InstallDir": "$InstallDir = Get-OptionValue",
        "-BinDir": "$BinDir = Get-OptionValue",
        "-NoPath": "$NoPath = $true",
        "-Uninstall": "$Uninstall = $true",
        "-Purge": "$Purge = $true",
        "-Help": "$Help = $true",
    }
    for option, fragment in expected.items():
        body = _ps_resolve_option(option)
        assert body is not None, f"{option} was rejected by install.ps1"
        assert fragment in body, f"{option} mapped to {body!r}"
    assert _ps_resolve_option("-DefinitelyNotAnOption") is None


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="pwsh is not available")
def test_windows_installer_parses_camelcase_switches_under_pwsh() -> None:
    result = subprocess.run(
        [
            shutil.which("pwsh") or "pwsh",
            "-NoProfile",
            "-File",
            str(ROOT / "install.ps1"),
            "-NoSetup",
            "-NoDeps",
            "-WithBridge",
            "-Help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "SoraAgent installer" in result.stdout


def test_windows_installer_protects_unmanaged_wrappers_and_cleans_desktop() -> None:
    text = (ROOT / "install.ps1").read_text(encoding="utf-8")

    assert "Test-ManagedWrapper" in text
    assert "sora-agent-backup" in text
    backup_line = text.index("backing up existing $cmd to $backup")
    assert backup_line < text.index("Set-Content -Path $cmd")
    assert '"sora-desktop"' in text
    assert '.local\\bin' in text


def test_windows_installer_skips_cli_probe_for_core_only() -> None:
    text = (ROOT / "install.ps1").read_text(encoding="utf-8")
    cli_check = text.index('$cliInstalled = $extrasList -contains "cli"')
    assert cli_check < text.index("sora_agent.cli --version")
