# Native Windows launcher; no Bash, symlinks, or Administrator privileges needed.
$ErrorActionPreference = "Stop"
if ($args.Count -eq 0 -or $args[0] -ne "search") {
    throw 'usage: run.ps1 search --provider <claude|codex|antigravity> "<question>"'
}
$scriptArgs = @($args | Select-Object -Skip 1)
$skillDir = Split-Path $PSScriptRoot -Parent
$skillItem = Get-Item -LiteralPath $skillDir -Force
if ($skillItem.Target) {
    $target = @($skillItem.Target)[0]
    if (-not [IO.Path]::IsPathRooted($target)) {
        $target = Join-Path (Split-Path $skillDir -Parent) $target
    }
    $skillDir = [IO.Path]::GetFullPath($target)
}
$scriptDir = Join-Path $skillDir "scripts"
$root = [IO.Path]::GetFullPath((Join-Path $skillDir "../.."))
$env:PYTHONPATH = $root + [IO.Path]::PathSeparator + $env:PYTHONPATH
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
# PowerShell 5 must also decode native output as UTF-8 before forwarding it.
$OutputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding

function Test-WritableDir([string]$Path) {
    if (-not $Path) { return $false }
    try {
        if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
            New-Item -ItemType Directory -Path $Path -Force | Out-Null
        }
        $probe = Join-Path $Path (".librarian-write-test-" + [guid]::NewGuid().ToString("N"))
        [IO.File]::WriteAllText($probe, "")
        Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
        return $true
    } catch {
        return $false
    }
}

function Get-FallbackUvRoot {
    # Prefer TEMP (survives across tasks); fall back to the workspace when TEMP is blocked.
    $candidates = @()
    $tempPath = [IO.Path]::GetTempPath()
    if ($tempPath) {
        $candidates += (Join-Path $tempPath "librarian-uv")
    }
    $currentPath = (Get-Location).Path
    if ($currentPath) {
        $candidates += (Join-Path $currentPath ".librarian-uv")
    }
    foreach ($candidate in $candidates) {
        if (Test-WritableDir $candidate) {
            return $candidate
        }
    }
    return $null
}

$python = $env:LIBRARIAN_PYTHON
if (-not $python) {
    $trackedVars = @(
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "UV_PROJECT_ENVIRONMENT",
        "UV_SYSTEM_CERTS",
        "UV_NATIVE_TLS",
        "UV_PYTHON_PREFERENCE"
    )
    $previousEnv = @{}
    foreach ($name in $trackedVars) {
        $item = Get-Item -Path "Env:$name" -ErrorAction SilentlyContinue
        $previousEnv[$name] = if ($item) { $item.Value } else { $null }
    }
    try {
        $env:PATH += [IO.Path]::PathSeparator + "$HOME/.local/bin" + [IO.Path]::PathSeparator + "$HOME/.cargo/bin"
        $uv = (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source

        # Sandboxed Windows hosts often block %LOCALAPPDATA% or %APPDATA%; redirect
        # uv's writable directories automatically before uv runs.
        $localAppData = [Environment]::GetFolderPath('LocalApplicationData')
        $defaultCacheDir = if ($localAppData) { Join-Path $localAppData 'uv\cache' } else { "" }
        if ($uv -and -not $env:UV_CACHE_DIR) {
            $ErrorActionPreference = "Continue"
            $detectedCache = (& $uv cache dir 2>$null | Select-Object -First 1)
            $detectCode = $LASTEXITCODE
            $ErrorActionPreference = "Stop"
            if ($detectCode -eq 0 -and $detectedCache) {
                $defaultCacheDir = $detectedCache.Trim()
            }
        }
        $fallbackRoot = $null
        if (-not $env:UV_CACHE_DIR -and -not (Test-WritableDir $defaultCacheDir)) {
            $fallbackRoot = Get-FallbackUvRoot
            if ($fallbackRoot) {
                $env:UV_CACHE_DIR = Join-Path $fallbackRoot "cache"
            }
        }

        if (-not $uv) {
            $uvCache = if ($env:UV_CACHE_DIR) { $env:UV_CACHE_DIR } else { $defaultCacheDir }
            if (-not $uvCache) {
                throw '[Librarian] Python setup: could not determine a writable uv cache directory.'
            }
            $uvBinDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath((Join-Path $uvCache 'librarian-bin'))
            $uv = Join-Path $uvBinDir 'uv.exe'
            if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) {
                [Console]::Error.WriteLine('[Librarian] Python setup: installing uv from astral.sh.')
                $previousInstallDir = $env:UV_UNMANAGED_INSTALL
                try {
                    $env:UV_UNMANAGED_INSTALL = $uvBinDir
                    $installer = Invoke-RestMethod -UseBasicParsing -TimeoutSec 60 -Uri 'https://astral.sh/uv/0.12.0/install.ps1'
                    & ([ScriptBlock]::Create($installer)) | Out-Host
                } finally {
                    $env:UV_UNMANAGED_INSTALL = $previousInstallDir
                }
                if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) {
                    throw '[Librarian] Python setup: the uv installer did not produce uv.exe.'
                }
            }
        }

        # uv stores managed Pythons under %APPDATA%\uv\python on Windows (reported by
        # `uv python dir`); probe that path once uv is available.
        if (-not $env:UV_PYTHON_INSTALL_DIR) {
            $appData = [Environment]::GetFolderPath('ApplicationData')
            $defaultPythonDir = if ($appData) { Join-Path $appData 'uv\python' } else { "" }
            $ErrorActionPreference = "Continue"
            $detectedPythonDir = (& $uv python dir 2>$null | Select-Object -First 1)
            $detectPythonCode = $LASTEXITCODE
            $ErrorActionPreference = "Stop"
            if ($detectPythonCode -eq 0 -and $detectedPythonDir) {
                $defaultPythonDir = $detectedPythonDir.Trim()
            }
            if (-not (Test-WritableDir $defaultPythonDir)) {
                if (-not $fallbackRoot) {
                    $fallbackRoot = Get-FallbackUvRoot
                }
                if ($fallbackRoot) {
                    $env:UV_PYTHON_INSTALL_DIR = Join-Path $fallbackRoot "python"
                }
            }
        }

        # Trust the Windows certificate store by default so corporate proxies and
        # antivirus HTTPS scanners do not break uv package downloads.
        if (-not $env:UV_SYSTEM_CERTS -and -not $env:UV_NATIVE_TLS) {
            $ErrorActionPreference = "Continue"
            $uvHelp = ((& $uv --help 2>&1) | Out-String)
            $ErrorActionPreference = "Stop"
            if ($uvHelp -match '--system-certs') {
                $env:UV_SYSTEM_CERTS = "true"
            } else {
                $env:UV_NATIVE_TLS = "true"
            }
        }

        # Use an already-installed system Python >=3.11 before downloading a managed
        # build; uv still downloads one automatically when no suitable Python exists.
        if (-not $env:UV_PYTHON_PREFERENCE -and -not $env:UV_PYTHON) {
            $env:UV_PYTHON_PREFERENCE = "system"
        }

        # The plugin checkout can be read-only. Use a cache environment per lockfile.
        if (-not $env:UV_PROJECT_ENVIRONMENT) {
            $cacheDir = & $uv cache dir
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            $lockHash = (Get-FileHash -LiteralPath (Join-Path $root "uv.lock")).Hash
            $env:UV_PROJECT_ENVIRONMENT = Join-Path (Join-Path $cacheDir "librarian") $lockHash
        }

        $syncArgs = @("sync", "--project", $root, "--locked", "--no-dev")
        # Windows PowerShell 5 treats redirected native stderr as ErrorRecords.
        $ErrorActionPreference = "Continue"
        $setup = & $uv @syncArgs 2>&1
        $setupCode = $LASTEXITCODE
        $setupText = ($setup | ForEach-Object { $_.ToString() }) -join [Environment]::NewLine
        if ($setupText.Trim()) {
            [Console]::Error.WriteLine($setupText.TrimEnd())
        }
        if ($setupCode -ne 0 -and $setupText -match 'Missing expected target directory for Python minor version link at\s+["'']?([^\r\n"'']+)') {
            $candidate = Join-Path $Matches[1].Trim() "python.exe"
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                & $candidate -c "import sys; assert sys.version_info >= (3, 11)" 2>&1 | Out-Null
                if ($LASTEXITCODE -eq 0) {
                    [Console]::Error.WriteLine("[Librarian] Python setup: retrying once with $candidate")
                    $retry = & $uv @syncArgs --python $candidate 2>&1
                    $setupCode = $LASTEXITCODE
                    $retryText = ($retry | ForEach-Object { $_.ToString() }) -join [Environment]::NewLine
                    if ($retryText.Trim()) {
                        [Console]::Error.WriteLine($retryText.TrimEnd())
                    }
                }
            }
        }
        $ErrorActionPreference = "Stop"
        if ($setupCode -ne 0) {
            [Console]::Error.WriteLine("[Librarian] Python setup failed. Use the uv error above and read references/troubleshooting.md for setup recovery.")
            exit $setupCode
        }
        & $uv run --no-sync --project $root python (Join-Path $scriptDir "search.py") @scriptArgs
        exit $LASTEXITCODE
    } finally {
        foreach ($name in $trackedVars) {
            if ($null -eq $previousEnv[$name]) {
                Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
            } else {
                Set-Item -Path "Env:$name" -Value $previousEnv[$name]
            }
        }
    }
}
& $python (Join-Path $scriptDir "search.py") @scriptArgs
exit $LASTEXITCODE
