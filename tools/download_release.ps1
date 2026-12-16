param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [int]$Throttle = 6
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root "downloads\$Tag"
$chunks = Join-Path $dir 'chunks'
New-Item -ItemType Directory -Force -Path $chunks | Out-Null
$api = "https://api.github.com/repos/Algashev1/xyzibd-gear-training/releases/tags/$Tag"
$release = Invoke-RestMethod -Uri $api -Headers @{ 'User-Agent' = 'dsh' }
$assets = $release.assets | Where-Object { $_.name -match '\.zip\.\d{3}$' }
Write-Output "$Tag : $($assets.Count) chunk assets"
$assets | ForEach-Object -ThrottleLimit $Throttle -Parallel {
  $a = $_
  $dest = Join-Path $using:chunks $a.name
  if ((Test-Path $dest) -and ((Get-Item $dest).Length -eq $a.size)) { return }
  for ($try = 1; $try -le 5; $try++) {
    try {
      Invoke-WebRequest -Uri $a.browser_download_url -OutFile "$dest.part" -UseBasicParsing -TimeoutSec 300
      Move-Item -Force "$dest.part" $dest
      return
    } catch {
      Start-Sleep -Seconds (2 * $try)
    }
  }
  Write-Output "FAILED $($a.name)"
}
$got = (Get-ChildItem $chunks -File | Measure-Object Length -Sum)
Write-Output ("downloaded {0} files, {1:N2} GB" -f $got.Count, ($got.Sum / 1GB))
