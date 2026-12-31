param([switch]$Force)

# Install the HOMEWORK skill into the DSH user skills directory.
# Source is week11/skill/financial_claim_audit (classroom folders are read-only).
# DSH requires a kebab-case name, so only the installed copy changes frontmatter:
# financial_claim_audit -> financial-claim-audit. Body and references stay identical.
# ASCII-only on purpose: Windows PowerShell 5 reads BOM-less files as ANSI.

$ErrorActionPreference = 'Stop'
$Source = Join-Path $PSScriptRoot 'skill\financial_claim_audit'
$Dest = Join-Path $env:USERPROFILE '.dsh\skills\financial-claim-audit'

if (-not (Test-Path (Join-Path $Source 'SKILL.md'))) {
    throw "Skill source not found: $Source"
}
if ((Test-Path $Dest) -and -not $Force) {
    throw "Destination exists: $Dest. Pass -Force to overwrite."
}

$refDir = Join-Path $Dest 'references'
New-Item -ItemType Directory -Force -Path $refDir | Out-Null
Copy-Item -Force (Join-Path $Source 'SKILL.md') (Join-Path $Dest 'SKILL.md')
$refs = Get-ChildItem (Join-Path $Source 'references') -File
foreach ($ref in $refs) {
    Copy-Item -Force $ref.FullName (Join-Path $refDir $ref.Name)
}

$p = Join-Path $Dest 'SKILL.md'
$utf8 = [System.Text.UTF8Encoding]::new($false)
$text = [System.IO.File]::ReadAllText($p, $utf8)
$text = $text -replace '(?m)^name: financial_claim_audit$', 'name: financial-claim-audit'
[System.IO.File]::WriteAllText($p, $text, $utf8)

Write-Output "Installed: $Dest"
Write-Output "In DSH call: skill(name='financial-claim-audit')"
