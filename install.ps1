<#
.SYNOPSIS
    SoraAgent one-line installer for Windows.

.DESCRIPTION
    Installs SoraAgent into an isolated virtual environment, puts the sora,
    sora-gateway, and sora-memory commands on your PATH, and launches the
    Recommended or Advanced setup wizard. Both setup paths offer to install and
    start the SoraDesk bridge. Missing system prerequisites (Python 3.11+ and pip)
    are installed with winget when available; use -NoDeps to skip that step.
    Use -NoSetup for install-only, -WithBridge or -NoBridge to pre-answer the
    bridge step. Run `sora update` to upgrade. Requires Python 3.11 or newer.

.EXAMPLE
    irm https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/install.ps1 | iex

.EXAMPLE
    & ([scriptblock]::Create((irm https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/install.ps1))) -Mode recommended

.EXAMPLE
    $env:SORA_EXTRAS = "none"; irm https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/install.ps1 | iex

.EXAMPLE
    & ([scriptblock]::Create((irm https://raw.githubusercontent.com/Mochi-Sora/SoraAgent/main/install.ps1))) -Uninstall
#>
& {
    param([object[]]$argList)

    $ErrorActionPreference = "Stop"
    $Repo = if ($env:SORA_REPO) { $env:SORA_REPO } else { "Mochi-Sora/SoraAgent" }
    $Package = "sora-agent"
    $DefaultExtras = "openai,memory,cli,files"
    $sourceState = @{ Temp = $null }

    # Arguments are parsed manually because `param()` is not valid when a
    # script is executed through `irm ... | iex`. This also keeps direct
    # .ps1 execution and invoked script blocks working.
    $Version = if ($env:SORA_VERSION) { $env:SORA_VERSION } else { "latest" }
    $Extras = if ($null -ne $env:SORA_EXTRAS) { $env:SORA_EXTRAS } else { $DefaultExtras }
    $Mode = $env:SORA_MODE
    $Bridge = $env:SORA_BRIDGE
    $Source = $env:SORA_SOURCE
    $InstallDir = $env:SORA_INSTALL_DIR
    $BinDir = $env:SORA_BIN_DIR
    $Uninstall = $false
    $Purge = $false
    $NoPath = $false
    $NoSetup = $false
    $InstallDeps = $true
    if ($env:SORA_NO_DEPS -and $env:SORA_NO_DEPS -match '^(1|true|yes|on)$') {
        $InstallDeps = $false
    }
    $Help = $false

    function Get-OptionValue {
        param(
            [string]$Option,
            [string]$InlineValue,
            [int]$Index,
            [object[]]$Arguments
        )
        if ($InlineValue) { return $InlineValue }
        if ($Index + 1 -ge $Arguments.Count) { throw "$Option requires a value" }
        return [string]$Arguments[$Index + 1]
    }

    for ($i = 0; $i -lt $argList.Count; $i++) {
        $arg = [string]$argList[$i]
        $option = $arg
        $inline = ""
        if ($arg -match '^([^=]+)=(.+)$') {
            $option = $Matches[1]
            $inline = $Matches[2]
        }

        switch -Regex ($option) {
            '^(--?version|-v)$' {
                $Version = Get-OptionValue -Option $option -InlineValue $inline -Index $i -Arguments $argList
                if (-not $inline) { $i++ }
                break
            }
            '^(--?extras|-e)$' {
                $Extras = Get-OptionValue -Option $option -InlineValue $inline -Index $i -Arguments $argList
                if (-not $inline) { $i++ }
                break
            }
            '^(--?mode|-m)$' {
                $Mode = Get-OptionValue -Option $option -InlineValue $inline -Index $i -Arguments $argList
                if (-not $inline) { $i++ }
                break
            }
            '^(--?no-setup|--?NoSetup)$' { $NoSetup = $true; break }
            '^(--?with-bridge|--?WithBridge)$' { $Bridge = "install"; break }
            '^(--?no-bridge|--?NoBridge)$' { $Bridge = "skip"; break }
            '^(--?source)$' {
                $Source = Get-OptionValue -Option $option -InlineValue $inline -Index $i -Arguments $argList
                if (-not $inline) { $i++ }
                break
            }
            '^(--?installdir|--install-dir)$' {
                $InstallDir = Get-OptionValue -Option $option -InlineValue $inline -Index $i -Arguments $argList
                if (-not $inline) { $i++ }
                break
            }
            '^(--?bindir|--bin-dir)$' {
                $BinDir = Get-OptionValue -Option $option -InlineValue $inline -Index $i -Arguments $argList
                if (-not $inline) { $i++ }
                break
            }
            '^(--?nopath|--no-path)$' { $NoPath = $true; break }
            '^(--?no-deps|--?NoDeps)$' { $InstallDeps = $false; break }
            '^(--?uninstall)$' { $Uninstall = $true; break }
            '^(--?purge)$' { $Purge = $true; break }
            '^(--?help|-h)$' { $Help = $true; break }
            default { throw "unknown option: $arg (try -Help)" }
        }
    }

    if (-not $InstallDir) {
        if ($env:LOCALAPPDATA) {
            $InstallDir = Join-Path $env:LOCALAPPDATA "SoraAgent"
        } else {
            $InstallDir = Join-Path $HOME ".local\share\sora-agent"
        }
    }
    if (-not $BinDir) { $BinDir = Join-Path $InstallDir "bin" }

    function Write-Info([string]$Message) {
        Write-Host "  $Message"
    }

    function Write-Warn([string]$Message) {
        Write-Host "warning: $Message" -ForegroundColor Yellow
    }

    function Assert-SafeDirectory([string]$Directory, [string]$Label) {
        if (-not $Directory) { throw "$Label is empty" }
        $full = [IO.Path]::GetFullPath($Directory).TrimEnd('\')
        $root = [IO.Path]::GetPathRoot($full).TrimEnd('\')
        if (-not $full -or $full -eq $root) {
            throw "$Label must not be a drive root"
        }
        if ($HOME) {
            $homeDir = [IO.Path]::GetFullPath($HOME).TrimEnd('\')
            if ($full -eq $homeDir) { throw "$Label must not be HOME" }
            if ($homeDir.StartsWith($full + '\', [StringComparison]::OrdinalIgnoreCase)) {
                throw "$Label must not be an ancestor of HOME"
            }
        }
    }

    function Show-Usage {
        @"
SoraAgent installer

Usage:
  install.ps1 [options]

Options:
  -Version VERSION   Release tag to install, or "main" (default: latest)
  -Extras EXTRAS     Comma-separated extras, e.g. "openai,memory,cli,files",
                     or "none" for the dependency-free core
                     (default: $DefaultExtras)
  -Mode MODE         Start setup after installing: recommended or advanced
  -WithBridge        Install and start the SoraDesk bridge without asking
  -NoBridge          Skip the SoraDesk bridge step
  -NoSetup           Install only; do not launch the setup wizard
  -Source PATH       Install from a local checkout instead of GitHub
  -InstallDir DIR    Install root (default: $InstallDir)
  -BinDir DIR        Directory for command wrappers (default: $BinDir)
  -NoPath            Do not add the bin directory to your user PATH
  -NoDeps            Do not install missing system prerequisites
  -Uninstall         Remove SoraAgent
  -Purge             With -Uninstall, also delete ~\.sora_agent data
  -Help              Show this help

Environment variables:
  SORA_VERSION, SORA_EXTRAS, SORA_MODE, SORA_SOURCE, SORA_INSTALL_DIR,
  SORA_BIN_DIR, SORA_PYTHON, SORA_REPO, SORA_BRIDGE, SORA_NO_DEPS

Examples:
  irm .../install.ps1 | iex
  & ([scriptblock]::Create((irm .../install.ps1))) -Mode recommended
  & ([scriptblock]::Create((irm .../install.ps1))) -Mode advanced
  $env:SORA_EXTRAS = "none"; irm .../install.ps1 | iex
  & ([scriptblock]::Create((irm .../install.ps1))) -Version main -NoSetup
  & ([scriptblock]::Create((irm .../install.ps1))) -Uninstall
"@ | Write-Host
    }

    function Test-ManagedWrapper([string]$Path, [string]$Name) {
        if (-not (Test-Path $Path)) { return $false }
        $content = Get-Content -Raw $Path -ErrorAction SilentlyContinue
        if (-not $content) { return $false }
        return (
            $content -match 'managed by sora-agent installer' -or
            $content -match [regex]::Escape($InstallDir) -or
            $content -match [regex]::Escape("venv\Scripts\$Name.exe")
        )
    }

    function Remove-ManagedWrapper([string]$Path, [string]$Name) {
        if (-not (Test-Path $Path)) { return }
        if (Test-ManagedWrapper -Path $Path -Name $Name) {
            Remove-Item -Force $Path
        } else {
            Write-Warn "leaving $Path; it was not created by this installer"
        }
    }

    function Remove-FromUserPath([string]$Directory) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        if (-not $userPath) { return }
        $entries = @($userPath -split ";" | Where-Object { $_ -and $_.TrimEnd("\") -ne $Directory.TrimEnd("\") })
        if ($entries.Count -eq 0) {
            [Environment]::SetEnvironmentVariable("Path", $null, "User")
        } else {
            [Environment]::SetEnvironmentVariable("Path", ($entries -join ";"), "User")
        }
    }

    function Uninstall-SoraAgent {
        foreach ($name in @("sora", "sora-gateway", "sora-memory", "sora-desktop")) {
            foreach ($suffix in @(".cmd", ".ps1", ".bat")) {
                Remove-ManagedWrapper -Path (Join-Path $BinDir ($name + $suffix)) -Name $name
            }
        }
        if ($HOME) {
            $localBin = Join-Path $HOME ".local\bin"
            if ($localBin.TrimEnd("\") -ne $BinDir.TrimEnd("\")) {
                foreach ($suffix in @(".cmd", ".ps1", ".bat")) {
                    Remove-ManagedWrapper -Path (Join-Path $localBin ("sora-desktop" + $suffix)) -Name "sora-desktop"
                }
            }
        }

        if (Test-Path $InstallDir) {
            $venvConfig = Join-Path $InstallDir "venv\pyvenv.cfg"
            $runtimeMarker = Join-Path $InstallDir ".sora-agent-runtime"
            if ((Test-Path $venvConfig) -or (Test-Path $runtimeMarker)) {
                Write-Info "Removing $InstallDir"
                Remove-Item -Recurse -Force $InstallDir
            } else {
                Write-Warn "refusing to remove ${InstallDir}: it does not look like a SoraAgent install"
            }
        }

        Remove-FromUserPath $BinDir

        if ($Purge) {
            if (-not $HOME) { throw "HOME is not set; refusing to purge user data" }
            $dataDir = Join-Path $HOME ".sora_agent"
            if (Test-Path $dataDir) {
                Write-Info "Removing $dataDir (memory, identity, sessions, calendar)"
                Remove-Item -Recurse -Force $dataDir
            }
        } else {
            Write-Info "Keeping user data in $(Join-Path $HOME '.sora_agent') (use -Purge to delete it)"
        }

        Write-Host ""
        Write-Host "SoraAgent uninstalled."
    }

    function Find-Python {
        $commands = @()
        if ($env:SORA_PYTHON) {
            $file = $env:SORA_PYTHON
            if (-not (Get-Command $file -ErrorAction SilentlyContinue) -and -not (Test-Path $file)) {
                throw "SORA_PYTHON=$file was not found"
            }
            $commands += @{ File = $file; Args = @() }
        }
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $commands += @{ File = (Get-Command py).Source; Args = @("-3") }
        }
        if (Get-Command python -ErrorAction SilentlyContinue) {
            $commands += @{ File = (Get-Command python).Source; Args = @() }
        }
        if (Get-Command python3 -ErrorAction SilentlyContinue) {
            $commands += @{ File = (Get-Command python3).Source; Args = @() }
        }
        $pythonRoots = @()
        if ($env:LOCALAPPDATA) {
            $pythonRoots += Join-Path $env:LOCALAPPDATA "Programs\Python"
        }
        if ($env:ProgramFiles) {
            $pythonRoots += $env:ProgramFiles
        }
        foreach ($pythonRoot in $pythonRoots) {
            if (-not (Test-Path $pythonRoot)) { continue }
            foreach ($version in @("Python314", "Python313", "Python312", "Python311")) {
                $exe = Join-Path $pythonRoot "$version\python.exe"
                if (Test-Path $exe) { $commands += @{ File = $exe; Args = @() } }
            }
        }

        foreach ($candidate in $commands) {
            $check = @($candidate.Args) + @("-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)")
            & $candidate.File @check 2>$null
            if ($LASTEXITCODE -eq 0) { return $candidate }
        }

        throw "Python 3.11 or newer is required, but it was not found. Install it from https://www.python.org/downloads/ (or 'winget install Python.Python.3.12') and re-run this installer."
    }

    function Test-PythonAvailable {
        try {
            $null = Find-Python
            return $true
        } catch {
            return $false
        }
    }

    function Install-Dependencies {
        if (-not $InstallDeps) { return }
        if ($env:SORA_PYTHON) { return }
        if (Test-PythonAvailable) { return }

        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if (-not $winget) {
            Write-Warn "Python 3.11+ was not found and winget is unavailable."
            return
        }

        Write-Info "Python 3.11+ was not found; installing it with winget..."
        $wingetCommand = if ($winget.Source) { $winget.Source } else { "winget" }
        try {
            & $wingetCommand install --id Python.Python.3.13 -e --source winget --silent --accept-package-agreements --accept-source-agreements
        } catch {
            Write-Warn "winget could not install Python: $($_.Exception.Message)"
            return
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "winget could not install Python (exit $LASTEXITCODE)."
            return
        }

        $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $env:Path = (@($machinePath, $userPath, $env:Path) | Where-Object { $_ }) -join ";"

        if (-not (Test-PythonAvailable) -and $env:LOCALAPPDATA) {
            $launcher = Join-Path $env:LOCALAPPDATA "Programs\Python\Launcher\py.exe"
            if (Test-Path $launcher) {
                $env:Path = (Split-Path $launcher) + ";" + $env:Path
            }
        }
        if (-not (Test-PythonAvailable)) {
            Write-Warn "Python was installed but is not visible yet; open a new terminal and re-run the installer."
        }
    }

    function Resolve-Source {
        if ($Source) {
            if (-not (Test-Path $Source)) { throw "source directory not found: $Source" }
            $resolved = (Resolve-Path $Source).Path
            if (-not (Test-Path (Join-Path $resolved "pyproject.toml"))) {
                throw "$resolved does not look like a SoraAgent checkout (pyproject.toml missing)"
            }
            return $resolved
        }

        if ($Version -eq "latest") {
            Write-Info "Looking up the latest SoraAgent release..."
            try {
                $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -TimeoutSec 20 -Headers @{ Accept = "application/vnd.github+json" }
                $tag = $release.tag_name
            } catch {
                $tag = ""
            }
            if ($tag) {
                $ref = "refs/tags/$tag"
                $label = $tag
            } else {
                $ref = "refs/heads/main"
                $label = "main (no release found)"
            }
        } elseif ($Version -eq "main" -or $Version -eq "master") {
            $ref = "refs/heads/$Version"
            $label = $Version
        } else {
            $tag = $Version
            if (-not $tag.StartsWith("v")) { $tag = "v$tag" }
            $ref = "refs/tags/$tag"
            $label = $tag
        }

        $tmp = Join-Path ([IO.Path]::GetTempPath()) ("sora-agent-" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            $url = "https://github.com/$Repo/archive/$ref.zip"
            $zip = Join-Path $tmp "sora-agent.zip"
            Write-Info "Downloading SoraAgent $label..."
            try {
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
            } catch {
                throw "could not download $url"
            }
            Expand-Archive -Path $zip -DestinationPath $tmp -Force

            $dirs = @(Get-ChildItem -Path $tmp -Directory)
            if ($dirs.Count -eq 0) { throw "the downloaded archive did not contain a source directory" }
            $resolved = $dirs[0].FullName
            if (-not (Test-Path (Join-Path $resolved "pyproject.toml"))) {
                throw "$resolved does not look like a SoraAgent checkout (pyproject.toml missing)"
            }
            $sourceState.Temp = $tmp
            return $resolved
        } catch {
            Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
            throw
        }
    }

    if ($Help) {
        Show-Usage
        return
    }

    Assert-SafeDirectory $InstallDir "InstallDir"
    Assert-SafeDirectory $BinDir "BinDir"

    if ($Mode) { $Mode = ([string]$Mode).Trim().ToLowerInvariant() }
    if ($Mode -and $Mode -notin @("recommended", "advanced")) {
        throw "-Mode must be 'recommended' or 'advanced'"
    }
    if ($Bridge) { $Bridge = ([string]$Bridge).Trim().ToLowerInvariant() }
    if ($Bridge -and $Bridge -notin @("install", "start", "skip")) {
        throw "SORA_BRIDGE must be 'install', 'start', or 'skip'"
    }
    $ModeExplicit = [bool]$Mode
    if ($ModeExplicit -and -not $NoSetup) {
        $modeExtras = @()
        if ($Extras -and $Extras -ne "none") {
            $modeExtras = @($Extras -split "," | ForEach-Object { $_.Trim() })
        }
        if (-not ($modeExtras -contains "cli")) {
            throw "-Mode requires the 'cli' extra (current SORA_EXTRAS=$Extras)"
        }
    }

    if ($Uninstall) {
        Uninstall-SoraAgent
        return
    }

    if ($Purge) {
        throw "-Purge is only valid with -Uninstall"
    }

    if ((Test-Path $InstallDir) -and -not (Test-Path (Join-Path $InstallDir "venv\pyvenv.cfg"))) {
        $existing = Get-ChildItem -Force $InstallDir -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($existing) {
            throw "$InstallDir is not empty and does not look like a SoraAgent install"
        }
    }

    # GitHub requires TLS 1.2; Windows PowerShell 5.1 does not always enable it.
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch {
        # ignored; newer PowerShell versions do not need this
    }

    Install-Dependencies
    $python = Find-Python
    $pyArgs = @($python.Args)

    & $python.File @pyArgs -m pip --version 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Info "pip was not found for this Python; bootstrapping it..."
        & $python.File @pyArgs -m ensurepip --upgrade
        if ($LASTEXITCODE -ne 0) {
            throw "Python is missing pip and ensurepip failed; repair the Python installation and re-run"
        }
    }

    $pythonVersion = (& $python.File @pyArgs -c 'import sys; print("{}.{}.{}".format(*sys.version_info[:3]))' | Out-String).Trim()
    Write-Info "Using Python $pythonVersion"

    $venvDir = Join-Path $InstallDir "venv"
    $venvPython = Join-Path $venvDir "Scripts\python.exe"

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

    if (-not (Test-Path $venvPython)) {
        Write-Info "Creating virtual environment in $venvDir..."
        & $python.File @pyArgs -m venv $venvDir
        if ($LASTEXITCODE -ne 0) {
            Remove-Item -Recurse -Force $venvDir -ErrorAction SilentlyContinue
            throw "failed to create the virtual environment (ensure the Python venv module is available)"
        }
    }

    Write-Info "Installing $Package..."
    $pipLog = Join-Path ([IO.Path]::GetTempPath()) ("sora-agent-pip-" + [Guid]::NewGuid().ToString("N") + ".log")
    try {
        & $venvPython -m pip install --quiet --disable-pip-version-check --upgrade pip setuptools wheel *> $pipLog
        if ($LASTEXITCODE -ne 0) {
            Get-Content $pipLog | Write-Host
            throw "failed to update pip, setuptools, and wheel"
        }

        $sourceDir = Resolve-Source
        $spec = "."
        if ($Extras -and $Extras -ne "none") {
            $spec = ".[$Extras]"
        }

        Push-Location $sourceDir
        try {
            & $venvPython -m pip install --quiet --disable-pip-version-check --no-build-isolation --upgrade --force-reinstall --no-cache-dir $spec *> $pipLog
            if ($LASTEXITCODE -ne 0) {
                Get-Content $pipLog | Write-Host
                throw "pip install failed"
            }
        } finally {
            Pop-Location
        }
    } finally {
        Remove-Item -Force $pipLog -ErrorAction SilentlyContinue
        if ($sourceState.Temp) {
            Remove-Item -Recurse -Force $sourceState.Temp -ErrorAction SilentlyContinue
            $sourceState.Temp = $null
        }
    }

    $defaultBin = Join-Path $InstallDir "bin"
    $useRelativePaths = $BinDir.TrimEnd("\") -eq $defaultBin.TrimEnd("\")
    foreach ($name in @("sora", "sora-gateway", "sora-memory")) {
        $exe = Join-Path $venvDir "Scripts\$name.exe"
        if (-not (Test-Path $exe)) { throw "installation completed but $name.exe is missing" }
        $cmd = Join-Path $BinDir "$name.cmd"
        if (Test-Path $cmd) {
            if (Test-ManagedWrapper -Path $cmd -Name $name) {
                Remove-Item -Force $cmd
            } else {
                $backup = "$cmd.sora-agent-backup"
                if (Test-Path $backup) {
                    throw "$cmd was not created by this installer and $backup already exists; move it aside and re-run"
                }
                Write-Warn "backing up existing $cmd to $backup"
                Move-Item -Force $cmd $backup
            }
        }
        if ($useRelativePaths) {
            $target = "%~dp0..\venv\Scripts\$name.exe"
            Set-Content -Path $cmd -Value @("@echo off", "rem managed by sora-agent installer", "`"$target`" %*") -Encoding ASCII
        } else {
            Set-Content -Path $cmd -Value @("@echo off", "rem managed by sora-agent installer", "`"$exe`" %*") -Encoding Default
        }
    }

    if (-not $NoPath) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        if (-not $userPath) { $userPath = "" }
        $entries = @($userPath -split ";" | Where-Object { $_ })
        if (-not ($entries | Where-Object { $_.TrimEnd("\") -eq $BinDir.TrimEnd("\") })) {
            $newPath = if ($userPath) { "$BinDir;$userPath" } else { $BinDir }
            [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
            $env:Path = "$BinDir;$env:Path"
            Write-Host "Added $BinDir to your user PATH (open a new terminal to use it)."
        }
    }

    $extrasList = @()
    if ($Extras -and $Extras -ne "none") {
        $extrasList = @($Extras -split "," | ForEach-Object { $_.Trim() })
    }
    $cliInstalled = $extrasList -contains "cli"

    if ($cliInstalled) {
        & $venvPython -m sora_agent.cli --version 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Warn "sora did not start correctly" }
    }
    & $venvPython -m sora_agent.channels --help 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Warn "sora-gateway did not start correctly" }
    & $venvPython -m sora_agent.memory --help 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Warn "sora-memory did not start correctly" }

    Write-Host ""
    Write-Host "SoraAgent installed."
    Write-Host ""
    Write-Host "Install root: $InstallDir"
    Write-Host "Commands:     $BinDir"
    if (-not $NoSetup -and $cliInstalled) {
        if (-not $ModeExplicit -and (Test-Path (Join-Path $HOME ".sora_agent/config.json"))) {
            Write-Host ""
            Write-Host "Existing configuration found; leaving it unchanged."
            Write-Host "Run: sora setup (or pass -Mode to reconfigure now)"
        } else {
            if (-not $Mode) {
                Write-Host ""
                Write-Host "SoraAgent needs one setup choice:"
                Write-Host "  1) Recommended Setup (default) — everything on"
                Write-Host "  2) Advanced Setup — every optional subsystem starts off"
                $promptFailed = $false
                try {
                    $choice = Read-Host "Choose [1]"
                } catch {
                    $promptFailed = $true
                    $choice = ""
                }
                if ($promptFailed) {
                    Write-Warn "no console available for setup prompts; run: sora setup"
                    $Mode = ""
                } elseif ($choice -eq "2" -or $choice -match "^(a|advanced)$") {
                    $Mode = "advanced"
                } elseif ($choice -eq "" -or $choice -eq "1" -or $choice -match "^(r|recommended)$") {
                    $Mode = "recommended"
                } else {
                    Write-Warn "unknown setup choice; skipping the wizard"
                    $Mode = ""
                }
            }
            if ($Mode) {
                Write-Host ""
                Write-Host "Starting $Mode setup..."
                Write-Host ""
                if ($Bridge) { $env:SORA_BRIDGE = $Bridge }
                $env:SORA_BIN_DIR = $BinDir
                & $venvPython -m sora_agent.cli setup --mode $Mode
                if ($LASTEXITCODE -ne 0) {
                    Write-Warn "setup did not finish; run: sora setup --mode $Mode"
                }
            }
        }
    } elseif (-not $NoSetup -and -not $cliInstalled) {
        Write-Host ""
        Write-Host "The CLI extra is not installed, so the setup wizard cannot run."
        Write-Host "Re-run the installer with the default extras to configure Sora."
    }

    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "  sora chat"
    Write-Host "  sora --help"
    Write-Host "  sora-gateway --help"
    Write-Host "  sora-memory doctor"
    Write-Host ""
    if ($cliInstalled) {
        Write-Host "To upgrade later, run: sora update"
    } else {
        Write-Host "To upgrade later, re-run this installer (the CLI extra is not installed)."
    }
    Write-Host "To remove SoraAgent:"
    Write-Host "  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/$Repo/main/install.ps1))) -Uninstall"
} -argList $args
