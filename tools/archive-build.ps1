<#
.SYNOPSIS
    Archive a build's bin directory under a name that says which checkout it came from.

.DESCRIPTION
    Copies <BuildDir>\bin into bench\builds\<name>\bin so that an evaluation can tell the
    binaries apart after the working tree moves on.  Without -Name the folder is named from
    the BUILDINFO.json that build.ps1 writes next to the binaries: <git-short>[-dirty][_cuda-<archs>].
    Restore one by running it from its own bin (the engine binaries resolve beside the
    frontend), or by copying it back over build\bin.

    .\tools\archive-build.ps1                        # -> bench\builds\9c54bbf_dirty_cuda-120
    .\tools\archive-build.ps1 -Name ab-89            # explicit tag
    .\tools\archive-build.ps1 -BuildDir build-120 -Force
#>
param(
    [string]$BuildDir = "build",
    [string]$DestRoot = "bench\builds",
    [string]$Name = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $RepoRoot
try {
    $bin = Join-Path $BuildDir "bin"
    if (-not (Test-Path (Join-Path $bin "unbiased-strata.exe"))) {
        throw "no unbiased-strata.exe in '$bin' - run build.ps1 first"
    }
    $infoPath = Join-Path $bin "BUILDINFO.json"
    $info = $null
    if (Test-Path $infoPath) { $info = Get-Content $infoPath -Raw | ConvertFrom-Json }

    if (-not $Name) {
        if (-not $info -or -not $info.git_short) {
            throw "no BUILDINFO.json with a git commit in '$bin' (built by an older build.ps1?) - pass -Name"
        }
        $Name = $info.git_short
        if ($info.dirty) { $Name += "_dirty" }
        if ($info.cuda_archs) { $Name += "_cuda-" + ($info.cuda_archs -replace ";", "+") }
    }

    $dest = Join-Path $DestRoot $Name
    if (Test-Path $dest) {
        if (-not $Force) { throw "'$dest' exists already - use -Force to replace it" }
        Remove-Item -LiteralPath $dest -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Copy-Item -Path $bin -Destination (Join-Path $dest "bin") -Recurse
    if ($info -and $info.git_short) {
        $d = if ($info.dirty) { " (dirty: built from uncommitted work)" } else { "" }
        Write-Host "archived $($info.git_commit)$d archs=$($info.cuda_archs) -> $dest"
    } else {
        Write-Host "archived '$bin' -> $dest"
    }
}
finally {
    Pop-Location
}
