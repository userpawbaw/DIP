param(
    [string]$OutputDir = (Join-Path $PSScriptRoot 'checkpoints'),
    [int]$IntervalSeconds = 2,
    [string]$TempRoot = $env:TEMP,
    [string]$SessionName,
    [switch]$Once
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$seen = @{}
Get-ChildItem -LiteralPath $OutputDir -Filter '*.pt' -File | ForEach-Object { $seen[(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash] = $true }
Write-Host "Watching $TempRoot for InvertedPendulum-* / latest.pt. Ctrl+C to stop."
Write-Host "Backup destination: $OutputDir"
while ($true) {
    $dirs = Get-ChildItem -LiteralPath $TempRoot -Directory -Filter 'InvertedPendulum-*' -ErrorAction SilentlyContinue
    if ($SessionName) {
        $dirs = $dirs | Where-Object Name -eq $SessionName
    }
    foreach ($dir in $dirs) {
        $source = Join-Path $dir.FullName 'latest.pt'
        if (!(Test-Path -LiteralPath $source -PathType Leaf)) { continue }
        $stage = Join-Path $OutputDir ('.copy-' + [guid]::NewGuid().ToString('N') + '.tmp')
        try {
            $before = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
            if ($seen.ContainsKey($before)) { continue }
            Copy-Item -LiteralPath $source -Destination $stage
            $copied = (Get-FileHash -LiteralPath $stage -Algorithm SHA256).Hash
            $after = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
            if ($before -ne $copied -or $copied -ne $after) { continue }
            $name = (Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '_' + $dir.Name + '_' + $copied.Substring(0,12) + '.pt'
            $dest = Join-Path $OutputDir $name
            Move-Item -LiteralPath $stage -Destination $dest
            $seen[$copied] = $true
            [pscustomobject]@{time=(Get-Date -Format o); source=$source; backup=$name; sha256=$copied} | Export-Csv -LiteralPath (Join-Path $OutputDir 'manifest.csv') -Append -NoTypeInformation -Encoding UTF8
            Write-Host "Saved: $name"
        } catch { Write-Warning $_.Exception.Message } finally { if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Force } }
    }
    if ($Once) { break }
    Start-Sleep -Seconds ([Math]::Max(1,$IntervalSeconds))
}
