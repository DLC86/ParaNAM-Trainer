[CmdletBinding()]
param(
    [string]$Tag,
    [string]$KeyPath = (Join-Path $HOME ".paranam-signing\private_key.pem"),
    [string]$Workflow,
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "Install GitHub CLI (winget install --id GitHub.cli) and run gh auth login."
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is required. Run this script from a trusted local repository checkout."
}
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "Install Python 3.11 or later with the Windows Python launcher."
}
$arguments = @((Join-Path $PSScriptRoot "sign_draft_release.py"), "--key", $KeyPath)
if ($Tag) { $arguments += @("--tag", $Tag) }
if ($Workflow) { $arguments += @("--workflow", $Workflow) }
if ($VerifyOnly) { $arguments += "--verify-only" }
& py -3 @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Release signing did not complete successfully. Do not publish the draft; inspect the error and retry."
}
