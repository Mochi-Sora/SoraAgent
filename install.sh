#!/usr/bin/env bash
# SoraAgent one-line installer for macOS and Linux.
#
#   curl -fsSL https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/install.sh | bash
#
# Installs SoraAgent into an isolated virtual environment, puts the `sora`,
# `sora-gateway`, and `sora-memory` commands on your PATH, and launches the
# Recommended or Advanced setup wizard. Missing system prerequisites (curl/wget,
# tar, and Python 3.11+) are installed with the detected package manager first,
# falling back to a standalone Python build; use --no-deps to skip that step.
# Both setup paths offer to install and
# start the SoraDesk bridge. Use --no-setup for install-only, --with-bridge or
# --no-bridge to pre-answer the bridge step. Run `sora update` to upgrade.
# Requires Python 3.11 or newer.
set -euo pipefail

REPO="${SORA_REPO:-Mochi-Sora/SoraAgent}"
PACKAGE="sora-agent"
DEFAULT_EXTRAS="openai,memory,cli,files"

VERSION="${SORA_VERSION:-latest}"
EXTRAS="${SORA_EXTRAS-$DEFAULT_EXTRAS}"
MODE="${SORA_MODE:-}"
BRIDGE="${SORA_BRIDGE:-}"
SOURCE="${SORA_SOURCE:-}"
INSTALL_DIR="${SORA_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/sora-agent}"
BIN_DIR="${SORA_BIN_DIR:-$HOME/.local/bin}"
PYTHON_BIN="${SORA_PYTHON:-}"

UNINSTALL=0
PURGE=0
NO_PATH=0
NO_SETUP=0
INSTALL_DEPS=1
case "${SORA_NO_DEPS:-}" in
    1|true|TRUE|yes|YES|on|ON) INSTALL_DEPS=0 ;;
esac

usage() {
    cat <<EOF
SoraAgent installer

Usage:
  install.sh [options]

Options:
  -v, --version VERSION   Release tag to install, or "main" (default: latest)
  -e, --extras EXTRAS     Comma-separated extras, e.g. "openai,memory,cli,files",
                          or "none" for the dependency-free core
                          (default: $DEFAULT_EXTRAS)
  -m, --mode MODE         Start setup after installing: recommended or advanced
      --with-bridge       Install and start the SoraDesk bridge without asking
      --no-bridge         Skip the SoraDesk bridge step
      --no-setup          Install only; do not launch the setup wizard
      --source PATH       Install from a local checkout instead of GitHub
      --install-dir DIR   Install root (default: $INSTALL_DIR)
      --bin-dir DIR       Directory for command wrappers (default: $BIN_DIR)
      --no-path           Do not add the bin directory to your shell profile
      --no-deps           Do not install missing system prerequisites
      --uninstall         Remove SoraAgent
      --purge             With --uninstall, also delete ~/.sora_agent data
  -h, --help              Show this help

Environment variables:
  SORA_VERSION, SORA_EXTRAS, SORA_MODE, SORA_SOURCE, SORA_INSTALL_DIR,
  SORA_BIN_DIR, SORA_PYTHON, SORA_REPO, SORA_BRIDGE, SORA_NO_DEPS

Examples:
  curl -fsSL https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/install.sh | bash
  curl -fsSL .../install.sh | bash -s -- --mode recommended
  curl -fsSL .../install.sh | bash -s -- --mode advanced
  curl -fsSL .../install.sh | SORA_EXTRAS=none bash
  curl -fsSL .../install.sh | bash -s -- --version main --no-setup
  ./install.sh --uninstall
EOF
}

info() {
    printf '  %s\n' "$*"
}

warn() {
    printf 'warning: %s\n' "$*" >&2
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

extras_has_cli() {
    case ",$(printf '%s' "${EXTRAS:-}" | tr -d ' ')," in
        *",cli,"*) return 0 ;;
    esac
    return 1
}

is_dangerous_dir() {
    dir=${1%/}
    [ -n "$dir" ] || return 0
    case "$dir" in
        /*) ;;
        *) return 0 ;;
    esac
    case "/$dir/" in
        */../*|*/./*) return 0 ;;
    esac
    # Refuse a drive or filesystem root and any directory directly below it.
    if [ "$(dirname "$dir")" = "/" ]; then
        return 0
    fi
    if [ -n "${HOME:-}" ]; then
        home=${HOME%/}
        [ "$dir" = "$home" ] && return 0
        case "$home/" in
            "$dir/"*) return 0 ;;
        esac
    fi
    return 1
}

strip_path_block() {
    file=$1
    [ -f "$file" ] || return 0
    grep -qF '# >>> sora-agent >>>' "$file" 2>/dev/null || return 0
    tmp_file="$(mktemp "${TMPDIR:-/tmp}/sora-agent.rc.XXXXXX")"
    awk '
        $0 == "# >>> sora-agent >>>" {
            if (in_block) {
                pending = pending $0 ORS
            } else {
                in_block = 1
                pending = $0 ORS
            }
            next
        }
        $0 == "# <<< sora-agent <<<" {
            if (in_block) {
                in_block = 0
                pending = ""
                next
            }
            print
            next
        }
        in_block {
            pending = pending $0 ORS
            next
        }
        { print }
        END {
            if (in_block) { printf "%s", pending }
        }
    ' "$file" > "$tmp_file"
    cat "$tmp_file" > "$file"
    rm -f "$tmp_file"
}

wrapper_is_managed() {
    file=$1
    name=$2
    [ -f "$file" ] || return 1
    if grep -qF '# managed by sora-agent installer' "$file" 2>/dev/null; then
        return 0
    fi
    if [ -n "$name" ] && [ -n "${INSTALL_DIR:-}" ] \
        && grep -qF "$INSTALL_DIR/venv/bin/$name" "$file" 2>/dev/null; then
        return 0
    fi
    return 1
}

guard_wrapper_target() {
    target=$1
    name=$2
    [ -e "$target" ] || [ -L "$target" ] || return 0
    if wrapper_is_managed "$target" "$name"; then
        return 0
    fi
    backup="$target.sora-agent-backup"
    if [ -e "$backup" ] || [ -L "$backup" ]; then
        die "$target was not created by this installer and $backup already exists; move it aside and re-run"
    fi
    warn "backing up existing $target to $backup"
    mv "$target" "$backup"
}

remove_wrapper_file() {
    target=$1
    name=$2
    { [ -e "$target" ] || [ -L "$target" ]; } || return 0
    if wrapper_is_managed "$target" "$name"; then
        rm -f "$target"
    else
        warn "leaving $target; it was not created by this installer"
    fi
}

remove_wrappers() {
    for name in sora sora-gateway sora-memory; do
        remove_wrapper_file "$BIN_DIR/$name" "$name"
    done
    remove_wrapper_file "$BIN_DIR/sora-desktop" "sora-desktop"
    if [ -n "${HOME:-}" ]; then
        local_bin="${HOME%/}/.local/bin"
        if [ "${BIN_DIR%/}" != "$local_bin" ]; then
            remove_wrapper_file "$local_bin/sora-desktop" "sora-desktop"
        fi
    fi
}

uninstall() {
    remove_wrappers
    if [ -d "$INSTALL_DIR" ]; then
        if [ -f "$INSTALL_DIR/venv/pyvenv.cfg" ] \
            || [ -x "$INSTALL_DIR/venv/bin/sora" ] \
            || [ -f "$INSTALL_DIR/.sora-agent-runtime" ]; then
            info "Removing $INSTALL_DIR"
            rm -rf "$INSTALL_DIR"
        else
            warn "refusing to remove $INSTALL_DIR: it does not look like a SoraAgent install"
        fi
    fi

    for rc in "$HOME/.zshrc" "$HOME/.bashrc" "$HOME/.bash_profile" "$HOME/.profile"; do
        strip_path_block "$rc"
    done

    if [ "$PURGE" -eq 1 ]; then
        if [ -d "$HOME/.sora_agent" ]; then
            info "Removing $HOME/.sora_agent (memory, identity, sessions, calendar)"
            rm -rf "$HOME/.sora_agent"
        fi
    else
        info "Keeping user data in $HOME/.sora_agent (use --purge to delete it)"
    fi

    printf '\nSoraAgent uninstalled.\n'
    exit 0
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -v|--version)
            [ "$#" -ge 2 ] || die "--version requires a value"
            VERSION=$2
            shift 2
            ;;
        --version=*)
            VERSION=${1#*=}
            shift
            ;;
        -e|--extras)
            [ "$#" -ge 2 ] || die "--extras requires a value (or 'none')"
            EXTRAS=$2
            shift 2
            ;;
        --extras=*)
            EXTRAS=${1#*=}
            shift
            ;;
        -m|--mode)
            [ "$#" -ge 2 ] || die "--mode requires recommended or advanced"
            MODE=$2
            shift 2
            ;;
        --mode=*)
            MODE=${1#*=}
            shift
            ;;
        --with-bridge)
            BRIDGE="install"
            shift
            ;;
        --no-bridge)
            BRIDGE="skip"
            shift
            ;;
        --no-setup)
            NO_SETUP=1
            shift
            ;;
        --source)
            [ "$#" -ge 2 ] || die "--source requires a path"
            SOURCE=$2
            shift 2
            ;;
        --source=*)
            SOURCE=${1#*=}
            shift
            ;;
        --install-dir)
            [ "$#" -ge 2 ] || die "--install-dir requires a path"
            INSTALL_DIR=$2
            shift 2
            ;;
        --install-dir=*)
            INSTALL_DIR=${1#*=}
            shift
            ;;
        --bin-dir)
            [ "$#" -ge 2 ] || die "--bin-dir requires a path"
            BIN_DIR=$2
            shift 2
            ;;
        --bin-dir=*)
            BIN_DIR=${1#*=}
            shift
            ;;
        --no-path)
            NO_PATH=1
            shift
            ;;
        --no-deps)
            INSTALL_DEPS=0
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --purge)
            PURGE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1 (try --help)"
            ;;
    esac
done

if [ -z "${HOME:-}" ] || [ "$HOME" = "/" ]; then
    die "HOME is not set safely"
fi
if is_dangerous_dir "$INSTALL_DIR"; then
    die "refusing to use $INSTALL_DIR as the install root"
fi
if is_dangerous_dir "$BIN_DIR"; then
    die "refusing to use $BIN_DIR as the command directory"
fi

if [ "$UNINSTALL" -eq 1 ]; then
    uninstall
fi

if [ "$PURGE" -eq 1 ]; then
    die "--purge is only valid with --uninstall"
fi

MODE=$(printf '%s' "$MODE" | tr '[:upper:]' '[:lower:]')
case "$MODE" in
    ""|recommended|advanced) ;;
    *) die "--mode must be 'recommended' or 'advanced'" ;;
esac
BRIDGE=$(printf '%s' "$BRIDGE" | tr '[:upper:]' '[:lower:]')
case "$BRIDGE" in
    ""|install|start|skip) ;;
    *) die "SORA_BRIDGE must be 'install', 'start', or 'skip'" ;;
esac
MODE_EXPLICIT=0
if [ -n "$MODE" ]; then
    MODE_EXPLICIT=1
    if [ "$NO_SETUP" -eq 0 ]; then
        if ! extras_has_cli; then
            die "--mode requires the 'cli' extra (current SORA_EXTRAS=$EXTRAS)"
        fi
    fi
fi

if [ -d "$INSTALL_DIR" ] && [ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null || true)" ] \
    && [ ! -f "$INSTALL_DIR/venv/pyvenv.cfg" ] \
    && [ ! -f "$INSTALL_DIR/.sora-agent-runtime" ]; then
    die "$INSTALL_DIR is not empty and does not look like a SoraAgent install"
fi

VENV_DIR="$INSTALL_DIR/venv"
VENV_PY="$VENV_DIR/bin/python"

PM=""
APT_UPDATED=0

has_managed_python() {
    if [ -n "${INSTALL_DIR:-}" ]; then
        if [ -x "$INSTALL_DIR/venv/bin/python" ] \
            && "$INSTALL_DIR/venv/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            return 0
        fi
        if [ -x "${VENV_PY:-}" ] \
            && "$VENV_PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            return 0
        fi
        if [ -d "$INSTALL_DIR/python" ]; then
            for version in python3.14 python3.13 python3.12 python3.11 python3 python; do
                # shellcheck disable=SC2140  # intentional: quoted prefix, glob, quoted suffix
                for candidate in "$INSTALL_DIR/python"/bin/"$version" "$INSTALL_DIR/python"/*/bin/"$version"; do
                    [ -x "$candidate" ] || continue
                    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
                        return 0
                    fi
                done
            done
        fi
    fi
    return 1
}

find_python_command() {
    for candidate in python3.14 python3.13 python3.12 python3.11 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 \
            && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            command -v "$candidate"
            return 0
        fi
    done
    return 1
}

detect_pkg_manager() {
    if [ -n "$PM" ]; then
        return 0
    fi
    for candidate in apt-get dnf yum pacman zypper apk brew; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PM=$candidate
            return 0
        fi
    done
    return 1
}

run_privileged() {
    if [ "$(id -u)" -eq 0 ]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        return 1
    fi
}

fetch_stdout() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --max-time 20 "$1"
    else
        wget -q --timeout=20 -O - "$1"
    fi
}

download() {
    url=$1
    dest=$2
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 --connect-timeout 15 "$url" -o "$dest"
    else
        wget -q --timeout=20 -O "$dest" "$url"
    fi
}

pkg_refresh() {
    [ -n "$PM" ] || return 1
    case "$PM" in
        apt-get)
            if [ "$APT_UPDATED" -eq 0 ]; then
                run_privileged env DEBIAN_FRONTEND=noninteractive apt-get update -qq \
                    || return 1
                APT_UPDATED=1
            fi
            ;;
    esac
    return 0
}

pkg_install() {
    [ -n "$PM" ] || return 1
    case "$PM" in
        apt-get)
            pkg_refresh || return 1
            run_privileged env DEBIAN_FRONTEND=noninteractive \
                apt-get install -y --no-install-recommends "$@"
            ;;
        dnf|yum) run_privileged "$PM" install -y "$@" ;;
        pacman) run_privileged pacman -Sy --needed --noconfirm "$@" ;;
        zypper) run_privileged zypper --non-interactive install "$@" ;;
        apk) run_privileged apk add --no-cache "$@" ;;
        brew) brew install "$@" ;;
        *) return 1 ;;
    esac
}

pkg_available() {
    case "$PM" in
        apt-get)
            apt-cache show "$1" >/dev/null 2>&1
            ;;
        dnf|yum)
            "$PM" -q list --available "$1" 2>/dev/null | awk -v pkg="$1" '
                $1 == pkg || index($1, pkg ".") == 1 { found = 1 }
                END { exit found ? 0 : 1 }
            '
            ;;
        zypper)
            zypper --non-interactive --quiet info "$1" >/dev/null 2>&1
            ;;
        *) return 1 ;;
    esac
}

install_python_from_pm() {
    case "$PM" in
        apt-get)
            pkg_refresh || true
            for base in python3.14 python3.13 python3.12 python3.11; do
                pkg_available "$base" || continue
                packages=("$base")
                if pkg_available "${base}-venv"; then
                    packages+=("${base}-venv")
                fi
                if pkg_available "${base}-pip"; then
                    packages+=("${base}-pip")
                fi
                pkg_install "${packages[@]}" && return 0
            done
            pkg_install python3 python3-venv python3-pip
            ;;
        dnf|yum)
            # EL8/EL9 default python3 is 3.9 or older; install a versioned
            # AppStream package such as python3.12 when it is available.
            for base in python3.14 python3.13 python3.12 python3.11; do
                pkg_available "$base" || continue
                packages=("$base")
                if pkg_available "${base}-venv"; then
                    packages+=("${base}-venv")
                fi
                if pkg_available "${base}-pip"; then
                    packages+=("${base}-pip")
                fi
                pkg_install "${packages[@]}" && return 0
            done
            return 1
            ;;
        pacman)
            pkg_install python python-pip
            ;;
        zypper)
            for base in python314 python313 python312 python311; do
                pkg_available "$base" || continue
                pkg_install "$base" && return 0
            done
            pkg_install python3 python3-pip
            ;;
        apk)
            pkg_install python3 py3-pip python3-dev gcc musl-dev libffi-dev openssl-dev
            ;;
        brew)
            brew install python@3.14 || brew install python@3.13 || brew install python
            ;;
        *) return 1 ;;
    esac
}

# Last resort for distributions whose repositories do not ship Python 3.11+
# (for example Ubuntu 22.04 or older). uv downloads a self-contained CPython
# build and keeps it under the install root so uninstall removes it too.
#
# The uv binary is fetched from a pinned GitHub release and its archive is
# verified against the embedded SHA-256 before being unpacked. Update
# UV_RELEASE and every UV_SHA256_* value together when bumping uv.
UV_RELEASE="0.14.0"
UV_SHA256_X86_64_APPLE_DARWIN="07fdb9ee2c47f75a690aa112499a47795d16f4d4c6003e1fb039d129a7f75f45"
UV_SHA256_AARCH64_APPLE_DARWIN="9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1"
UV_SHA256_X86_64_LINUX_GNU="5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9"
UV_SHA256_AARCH64_LINUX_GNU="8c02faed8eca1fba99194a9ee56c4795ff78d894bb28559cc2898257d7a88fef"
UV_SHA256_X86_64_LINUX_MUSL="faea6f7a44be208b108a0356a889cad02491e558920276c8622cf8c9d2caca08"
UV_SHA256_AARCH64_LINUX_MUSL="b2e6fd5c9810c7a510850c23d53b673c46c38cbdf88c20c20a4e2f2fcc6c699c"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$1" | awk '{print $NF}'
    else
        return 1
    fi
}

uv_target() {
    uv_system=$(uname -s 2>/dev/null || true)
    uv_machine=$(uname -m 2>/dev/null || true)
    case "$uv_machine" in
        x86_64|amd64) uv_machine="x86_64" ;;
        arm64|aarch64) uv_machine="aarch64" ;;
        *) return 1 ;;
    esac
    case "$uv_system" in
        Darwin)
            printf '%s-apple-darwin\n' "$uv_machine"
            ;;
        Linux)
            uv_libc="gnu"
            if [ -e /lib/ld-musl-x86_64.so.1 ] || [ -e /lib/ld-musl-aarch64.so.1 ]; then
                uv_libc="musl"
            elif command -v ldd >/dev/null 2>&1; then
                uv_ldd="$(ldd --version 2>&1 || true)"
                case "$uv_ldd" in
                    *[Mm][Uu][Ss][Ll]*) uv_libc="musl" ;;
                esac
            fi
            printf '%s-unknown-linux-%s\n' "$uv_machine" "$uv_libc"
            ;;
        *) return 1 ;;
    esac
}

uv_expected_sha256() {
    case "$1" in
        x86_64-apple-darwin) printf '%s\n' "$UV_SHA256_X86_64_APPLE_DARWIN" ;;
        aarch64-apple-darwin) printf '%s\n' "$UV_SHA256_AARCH64_APPLE_DARWIN" ;;
        x86_64-unknown-linux-gnu) printf '%s\n' "$UV_SHA256_X86_64_LINUX_GNU" ;;
        aarch64-unknown-linux-gnu) printf '%s\n' "$UV_SHA256_AARCH64_LINUX_GNU" ;;
        x86_64-unknown-linux-musl) printf '%s\n' "$UV_SHA256_X86_64_LINUX_MUSL" ;;
        aarch64-unknown-linux-musl) printf '%s\n' "$UV_SHA256_AARCH64_LINUX_MUSL" ;;
        *) return 1 ;;
    esac
}

install_python_standalone() {
    if [ -n "$PYTHON_BIN" ]; then
        return 0
    fi
    command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 || return 1
    [ -n "${INSTALL_DIR:-}" ] || return 1

    uv_dir="$INSTALL_DIR/uv"
    standalone_dir="$INSTALL_DIR/python"
    uv_bin="$uv_dir/uv"
    mkdir -p "$uv_dir" "$standalone_dir" || return 1
    : > "$INSTALL_DIR/.sora-agent-runtime" || return 1

    if [ ! -x "$uv_bin" ]; then
        uv_platform="$(uv_target || true)"
        if [ -z "$uv_platform" ]; then
            warn "uv does not publish a build for this platform"
            return 1
        fi
        uv_expected="$(uv_expected_sha256 "$uv_platform" || true)"
        if [ -z "$uv_expected" ]; then
            warn "no pinned uv checksum for $uv_platform"
            return 1
        fi
        if ! command -v sha256sum >/dev/null 2>&1 \
            && ! command -v shasum >/dev/null 2>&1 \
            && ! command -v openssl >/dev/null 2>&1; then
            warn "no SHA-256 tool (sha256sum, shasum, or openssl) is available to verify the uv download"
            return 1
        fi
        uv_work="$(mktemp -d "${TMPDIR:-/tmp}/sora-agent-uv.XXXXXX")" || return 1
        uv_archive="$uv_work/uv-$uv_platform.tar.gz"
        uv_extract_log="$uv_work/extract.log"
        if ! download "https://github.com/astral-sh/uv/releases/download/$UV_RELEASE/uv-$uv_platform.tar.gz" "$uv_archive"; then
            rm -rf "$uv_work"
            return 1
        fi
        uv_actual="$(sha256_file "$uv_archive" 2>/dev/null || true)"
        if [ "$uv_actual" != "$uv_expected" ]; then
            warn "uv download checksum mismatch for uv-$uv_platform.tar.gz"
            rm -rf "$uv_work"
            return 1
        fi
        if ! tar -xzf "$uv_archive" -C "$uv_work" "uv-$uv_platform/uv" >"$uv_extract_log" 2>&1; then
            cat "$uv_extract_log" >&2
            rm -rf "$uv_work"
            return 1
        fi
        uv_unpacked="$uv_work/uv-$uv_platform/uv"
        if [ ! -f "$uv_unpacked" ]; then
            warn "uv archive did not contain the uv binary"
            rm -rf "$uv_work"
            return 1
        fi
        if ! cp "$uv_unpacked" "$uv_bin.tmp" \
            || ! chmod 755 "$uv_bin.tmp" \
            || ! mv -f "$uv_bin.tmp" "$uv_bin"; then
            rm -f "$uv_bin.tmp"
            rm -rf "$uv_work"
            return 1
        fi
        rm -rf "$uv_work"
    fi
    if [ ! -x "$uv_bin" ]; then
        warn "uv was not installed at $uv_bin"
        return 1
    fi

    uv_log="$(mktemp "${TMPDIR:-/tmp}/sora-agent-uv-log.XXXXXX")" || return 1
    if ! UV_PYTHON_INSTALL_DIR="$standalone_dir" "$uv_bin" python install 3.12 \
        >"$uv_log" 2>&1; then
        cat "$uv_log" >&2
        rm -f "$uv_log"
        return 1
    fi
    rm -f "$uv_log"

    candidate="$(UV_PYTHON_INSTALL_DIR="$standalone_dir" UV_PYTHON_PREFERENCE=only-managed \
        "$uv_bin" python find 3.12 2>/dev/null || true)"
    [ -n "$candidate" ] || return 1
    [ -x "$candidate" ] || return 1
    "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null || return 1
    PYTHON_BIN=$candidate
    return 0
}

ensure_system_dependencies() {
    [ "$INSTALL_DEPS" -eq 1 ] || return 0

    missing=""
    if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
        missing="$missing curl"
    fi
    if ! command -v tar >/dev/null 2>&1; then
        missing="$missing tar"
    fi
    if [ -z "$PYTHON_BIN" ] && ! has_managed_python \
        && ! find_python_command >/dev/null 2>&1; then
        missing="$missing python"
    fi
    [ -n "$missing" ] || return 0

    if detect_pkg_manager; then
        info "Missing prerequisites:$missing; installing with $PM..."
        case " $missing " in
            *" curl "*) pkg_install curl ca-certificates || warn "could not install curl" ;;
        esac
        case " $missing " in
            *" tar "*) pkg_install tar || warn "could not install tar" ;;
        esac
        case " $missing " in
            *" python "*)
                if ! install_python_from_pm; then
                    warn "could not install Python 3.11+ with $PM"
                fi
                ;;
        esac
        hash -r 2>/dev/null || true
    else
        warn "missing prerequisites:$missing (no supported package manager was found)"
    fi

    case " $missing " in
        *" python "*)
            if [ -z "$PYTHON_BIN" ] && ! has_managed_python \
                && ! find_python_command >/dev/null 2>&1; then
                if [ -n "$PM" ]; then
                    warn "could not find Python 3.11+ from $PM; trying a standalone Python build"
                else
                    warn "could not find Python 3.11+; trying a standalone Python build"
                fi
                if install_python_standalone; then
                    info "Installed Python at $PYTHON_BIN"
                else
                    warn "could not install a standalone Python 3.11+ build"
                fi
            fi
            ;;
    esac
    hash -r 2>/dev/null || true
}

ensure_system_dependencies

command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 \
    || die "curl or wget is required to download SoraAgent"

find_python() {
    if [ -n "$PYTHON_BIN" ]; then
        if [ -x "$PYTHON_BIN" ]; then
            candidate=$PYTHON_BIN
        elif command -v "$PYTHON_BIN" >/dev/null 2>&1; then
            candidate="$(command -v "$PYTHON_BIN")"
        else
            die "SORA_PYTHON=$PYTHON_BIN was not found"
        fi
        if ! "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            die "SORA_PYTHON=$candidate is not Python 3.11 or newer"
        fi
        PYTHON_BIN=$candidate
        return 0
    fi

    managed_venv_py="${VENV_PY:-${VENV_DIR:-${INSTALL_DIR:-}/venv}/bin/python}"
    if [ -x "$managed_venv_py" ] \
        && "$managed_venv_py" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        PYTHON_BIN=$managed_venv_py
        return 0
    fi

    standalone_dir="${INSTALL_DIR:-}/python"
    if [ -n "${INSTALL_DIR:-}" ] && [ -d "$standalone_dir" ]; then
        uv_bin="$INSTALL_DIR/uv/uv"
        if [ -x "$uv_bin" ]; then
            candidate="$(UV_PYTHON_INSTALL_DIR="$standalone_dir" UV_PYTHON_PREFERENCE=only-managed \
                "$uv_bin" python find 3.12 2>/dev/null || true)"
            if [ -n "$candidate" ] && [ -x "$candidate" ] \
                && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
                PYTHON_BIN=$candidate
                return 0
            fi
        fi
        for version in python3.14 python3.13 python3.12 python3.11 python3 python; do
            for candidate in "$standalone_dir"/bin/"$version" "$standalone_dir"/*/bin/"$version"; do
                [ -x "$candidate" ] || continue
                if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
                    PYTHON_BIN=$candidate
                    return 0
                fi
            done
        done
    fi

    for candidate in python3.14 python3.13 python3.12 python3.11 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1; then
            candidate="$(command -v "$candidate")"
            if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
                PYTHON_BIN=$candidate
                return 0
            fi
        fi
    done

    die "Python 3.11 or newer is required, but it was not found. The installer tried your system package manager and a standalone Python build. On Ubuntu 22.04 or older, use deadsnakes or pyenv; on macOS, use Homebrew. Alternatively, install Python and set SORA_PYTHON, then re-run this installer."
}

latest_tag() {
    json="$(fetch_stdout "https://api.github.com/repos/$REPO/releases/latest" 2>/dev/null || true)"
    [ -n "$json" ] || return 1
    printf '%s' "$json" | "$PYTHON_BIN" -c '
import json
import sys

try:
    tag = json.load(sys.stdin).get("tag_name") or ""
except Exception:
    tag = ""
print(tag)
' 2>/dev/null
}

find_python
info "Using Python $("$PYTHON_BIN" -c 'import sys; print("{}.{}.{}".format(*sys.version_info[:3]))')"

TMP_DIR=""
GET_PIP=""
PIP_LOG="$(mktemp "${TMPDIR:-/tmp}/sora-agent.log.XXXXXX")"
cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
    if [ -n "$GET_PIP" ]; then
        rm -f "$GET_PIP"
    fi
    rm -f "$PIP_LOG"
}
trap cleanup EXIT

if [ -z "$SOURCE" ]; then
    if [ "$VERSION" = "latest" ]; then
        info "Looking up the latest SoraAgent release..."
        TAG="$(latest_tag || true)"
        if [ -n "$TAG" ]; then
            REF="refs/tags/$TAG"
            LABEL=$TAG
        else
            REF="refs/heads/main"
            LABEL="main (no release found)"
        fi
    elif [ "$VERSION" = "main" ] || [ "$VERSION" = "master" ]; then
        REF="refs/heads/$VERSION"
        LABEL=$VERSION
    else
        TAG=$VERSION
        case "$TAG" in
            v*) ;;
            *) TAG="v$TAG" ;;
        esac
        REF="refs/tags/$TAG"
        LABEL=$TAG
    fi

    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sora-agent.XXXXXX")"
    ARCHIVE="$TMP_DIR/sora-agent.tar.gz"
    URL="https://github.com/$REPO/archive/$REF.tar.gz"

    info "Downloading SoraAgent $LABEL..."
    if ! download "$URL" "$ARCHIVE"; then
        die "could not download $URL"
    fi
    if ! tar -xzf "$ARCHIVE" -C "$TMP_DIR"; then
        die "could not extract the downloaded archive"
    fi

    SOURCE=""
    for entry in "$TMP_DIR"/*; do
        if [ -d "$entry" ]; then
            SOURCE=$entry
            break
        fi
    done
    [ -n "$SOURCE" ] || die "the downloaded archive did not contain a source directory"
fi

[ -d "$SOURCE" ] || die "source directory not found: $SOURCE"
[ -f "$SOURCE/pyproject.toml" ] || die "$SOURCE does not look like a SoraAgent checkout (pyproject.toml missing)"

mkdir -p "$INSTALL_DIR" "$BIN_DIR"

if [ -x "$VENV_PY" ] && ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
    info "Existing virtual environment has no pip; rebuilding it..."
    rm -rf "$VENV_DIR"
    if [ "${PYTHON_BIN:-}" = "$VENV_PY" ]; then
        PYTHON_BIN=""
        find_python
    fi
fi

if [ ! -x "$VENV_PY" ]; then
    info "Creating virtual environment in $VENV_DIR..."
    if ! "$PYTHON_BIN" -m venv "$VENV_DIR" >"$PIP_LOG" 2>&1; then
        # Debian/Ubuntu ship ensurepip in a separate python3-venv package.
        # Create the environment without pip and bootstrap pip inside it, so
        # the installer does not need sudo or system packages.
        rm -rf "$VENV_DIR"
        info "ensurepip is unavailable; bootstrapping pip inside the virtual environment..."
        if ! "$PYTHON_BIN" -m venv --without-pip "$VENV_DIR" >"$PIP_LOG" 2>&1; then
            cat "$PIP_LOG" >&2
            rm -rf "$VENV_DIR"
            die "could not create a virtual environment (install python3-venv for your Python version)"
        fi
        GET_PIP="$(mktemp "${TMPDIR:-/tmp}/sora-agent-get-pip.XXXXXX")"
        if ! download "https://bootstrap.pypa.io/get-pip.py" "$GET_PIP"; then
            die "could not download the pip bootstrap script"
        fi
        if ! "$VENV_PY" "$GET_PIP" --quiet >"$PIP_LOG" 2>&1; then
            cat "$PIP_LOG" >&2
            die "could not bootstrap pip inside the virtual environment"
        fi
        rm -f "$GET_PIP"
        GET_PIP=""
    fi
fi

info "Installing $PACKAGE..."
if ! "$VENV_PY" -m pip install --quiet --disable-pip-version-check --upgrade pip setuptools wheel >"$PIP_LOG" 2>&1; then
    cat "$PIP_LOG" >&2
    die "failed to update pip, setuptools, and wheel"
fi

EXTRAS_SPEC=""
if [ -n "$EXTRAS" ] && [ "$EXTRAS" != "none" ]; then
    EXTRAS_SPEC="[$EXTRAS]"
fi

if ! (
    cd "$SOURCE"
    "$VENV_PY" -m pip install --quiet --disable-pip-version-check \
        --no-build-isolation --upgrade --force-reinstall --no-cache-dir ".$EXTRAS_SPEC"
) >"$PIP_LOG" 2>&1; then
    cat "$PIP_LOG" >&2
    die "pip install failed"
fi

for name in sora sora-gateway sora-memory; do
    target="$VENV_DIR/bin/$name"
    [ -x "$target" ] || die "installation completed but $name is missing"
    guard_wrapper_target "$BIN_DIR/$name" "$name"
    wrapper_tmp="$BIN_DIR/.sora-agent-$name.$$"
    quoted_target="$(printf '%q' "$target")"
    printf '#!/usr/bin/env sh\n# managed by sora-agent installer\nexec %s "$@"\n' "$quoted_target" > "$wrapper_tmp"
    chmod +x "$wrapper_tmp"
    mv -f "$wrapper_tmp" "$BIN_DIR/$name"
done

PATH_UPDATED=0
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *)
        if [ "$NO_PATH" -eq 0 ]; then
            case "${SHELL##*/}" in
                zsh) RC_FILE="$HOME/.zshrc" ;;
                bash)
                    if [ -f "$HOME/.bashrc" ]; then
                        RC_FILE="$HOME/.bashrc"
                    else
                        RC_FILE="$HOME/.bash_profile"
                    fi
                    ;;
                *) RC_FILE="$HOME/.profile" ;;
            esac
            [ -f "$RC_FILE" ] || : > "$RC_FILE"
            if ! grep -qF '# >>> sora-agent >>>' "$RC_FILE" 2>/dev/null; then
                quoted_bin="$(printf '%q' "$BIN_DIR")"
                {
                    printf '\n# >>> sora-agent >>>\n'
                    # shellcheck disable=SC2016  # the $PATH reference must stay literal in the profile
                    printf 'export PATH=%s:"$PATH"\n' "$quoted_bin"
                    printf '# <<< sora-agent <<<\n'
                } >> "$RC_FILE"
                PATH_UPDATED=1
            fi
        fi
        ;;
esac

verify_installation() {
    if extras_has_cli; then
        "$VENV_DIR/bin/sora" --version >/dev/null 2>&1 \
            || warn "sora did not start correctly"
    fi
    "$VENV_DIR/bin/sora-gateway" --help >/dev/null 2>&1 \
        || warn "sora-gateway did not start correctly"
    "$VENV_DIR/bin/sora-memory" --help >/dev/null 2>&1 \
        || warn "sora-memory did not start correctly"
}

verify_installation

printf '\nSoraAgent installed.\n\n'
printf 'Install root: %s\n' "$INSTALL_DIR"
printf 'Commands:     %s\n' "$BIN_DIR"

HAS_CLI=0
if extras_has_cli; then
    HAS_CLI=1
fi

if [ "$NO_SETUP" -eq 1 ]; then
    :
elif [ "$HAS_CLI" -eq 0 ]; then
    printf '\nThe CLI extra is not installed, so the setup wizard cannot run.\n'
    printf 'Re-run the installer with the default extras to configure Sora.\n'
elif [ "$MODE_EXPLICIT" -eq 0 ] && [ -f "$HOME/.sora_agent/config.json" ]; then
    printf '\nExisting configuration found at %s; leaving it unchanged.\n' "$HOME/.sora_agent/config.json"
    printf 'Run: %s setup   (or pass --mode to reconfigure now)\n' "$VENV_DIR/bin/sora"
else
    if ! { [ -r /dev/tty ] && exec 3</dev/tty; } 2>/dev/null; then
        printf '\nNo terminal is available for setup prompts. Run:\n'
        if [ -n "$MODE" ]; then
            printf '  %s setup --mode %s\n' "$VENV_DIR/bin/sora" "$MODE"
        else
            printf '  %s setup\n' "$VENV_DIR/bin/sora"
        fi
    else
        if [ -z "$MODE" ]; then
            printf '\nSoraAgent needs one setup choice:\n'
            printf '  1) Recommended Setup (default) — everything on\n'
            printf '  2) Advanced Setup — every optional subsystem starts off\n'
            printf 'Choose [1]: '
            choice=""
            read -r choice <&3 || true
            case "$choice" in
                2|a|A|advanced) MODE=advanced ;;
                *) MODE=recommended ;;
            esac
        fi
        printf '\nStarting %s setup...\n\n' "$MODE"
        if [ -n "$BRIDGE" ]; then
            export SORA_BRIDGE="$BRIDGE"
        fi
        export SORA_BIN_DIR="$BIN_DIR"
        if ! "$VENV_DIR/bin/sora" setup --mode "$MODE" <&3; then
            warn "setup did not finish; run: $VENV_DIR/bin/sora setup --mode $MODE"
        fi
        exec 3<&-
    fi
fi

printf '\nNext steps:\n'
printf '  sora chat\n'
printf '  sora --help\n'
printf '  sora-gateway --help\n'
printf '  sora-memory doctor\n\n'

case ":$PATH:" in
    *":$BIN_DIR:"*)
        ;;
    *)
        if [ "$PATH_UPDATED" -eq 1 ]; then
            printf '\n%s was added to %s. Restart your shell (or run: source %s)\n' "$BIN_DIR" "$RC_FILE" "$RC_FILE"
        else
            printf '\nAdd this to your shell profile to use the commands:\n'
            # shellcheck disable=SC2016  # the $PATH reference must stay literal in the hint
            printf '  export PATH="%s:$PATH"\n' "$BIN_DIR"
        fi
        ;;
esac

if [ "$HAS_CLI" -eq 1 ]; then
    printf '\nTo upgrade later, run: sora update\n'
else
    printf '\nTo upgrade later, re-run this installer (the CLI extra is not installed).\n'
fi
printf 'To remove SoraAgent: install.sh --uninstall\n'
