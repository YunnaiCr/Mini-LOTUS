# Sync the repo to a remote host without network access or credentials on the server.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\sync_remote.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\sync_remote.ps1 -Remote GB10_1

param(
    [string]$Remote = "GB10_3",
    [string]$Dest = "/home/wyx/yn_workspace"
)

$ErrorActionPreference = "Stop"

$repo = Split-Path $PSScriptRoot -Parent
$bundle = Join-Path (Split-Path $repo -Parent) "mini-lotus.bundle"

Push-Location $repo
try {
    $branch = (git rev-parse --abbrev-ref HEAD).Trim()
    Write-Host "[1/3] bundling branch '$branch' ..."
    git bundle create $bundle --all | Out-Null
    Write-Host ("      {0} ({1} bytes)" -f $bundle, (Get-Item $bundle).Length)

    Write-Host "[2/3] copying to $Remote ..."
    scp $bundle "${Remote}:/tmp/" | Out-Null

    Write-Host "[3/3] clone/pull on remote ..."
    $remoteCmd = @"
set -e
cd $Dest
if [ ! -d mini-lotus/.git ]; then
  rm -rf mini-lotus
  git clone -q /tmp/mini-lotus.bundle mini-lotus
  echo "  -> cloned"
fi
cd mini-lotus
BR=`$(git rev-parse --abbrev-ref HEAD)
git fetch -q /tmp/mini-lotus.bundle "refs/heads/`$BR:refs/remotes/bundle/`$BR"
git merge -q --ff-only "bundle/`$BR"
echo "  -> synced"
git log --oneline -1
"@
    ssh $Remote $remoteCmd
} finally {
    Pop-Location
}
