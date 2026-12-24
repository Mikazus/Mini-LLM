param(
    [string]$Version = "0.1.0",
    [switch]$NoCudaDlls
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "==> 1/5 Running release build..."
cargo build --release
if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }

$Dist = Join-Path $Root "dist"
$Staging = Join-Path $Dist "staging"
Remove-Item $Staging -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $Staging -Force | Out-Null

Write-Host "==> 2/5 Staging binary and docs..."
Copy-Item "target\release\mini-llm.exe" $Staging -Force
foreach ($doc in @("README.md", "LICENSE")) {
    if (Test-Path $doc) { Copy-Item $doc $Staging -Force }
}

if (-not $NoCudaDlls -and $env:CUDA_PATH) {
    Write-Host "==> 3/5 Staging CUDA runtime DLLs from $env:CUDA_PATH..."
    $CudaBins = @("$env:CUDA_PATH\bin", "$env:CUDA_PATH\bin\x64") | Where-Object { Test-Path $_ }
    $Patterns = @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")
    $FoundCount = 0
    foreach ($binDir in $CudaBins) {
        foreach ($pat in $Patterns) {
            $hits = Get-ChildItem -Path $binDir -Filter $pat -ErrorAction SilentlyContinue
            foreach ($dll in $hits) {
                Copy-Item $dll.FullName $Staging -Force
                Write-Host "    + $($dll.Name) (from $binDir)"
                $FoundCount++
            }
        }
    }
    if ($FoundCount -eq 0) {
        Write-Warning "No CUDA runtime DLLs matched under $env:CUDA_PATH. Installer will rely on system CUDA runtime."
    } else {
        Write-Host "    NOTE: Review NVIDIA CUDA EULA redistribution terms before uploading bundled DLLs publicly."
    }
} else {
    Write-Host "==> 3/5 Skipping CUDA DLL bundling (system CUDA runtime required)."
}

Write-Host "==> 4/5 Creating portable ZIP..."
$ZipPath = Join-Path $Dist "mini-llm-v$Version-win64-cuda-portable.zip"
Remove-Item $ZipPath -Force -ErrorAction SilentlyContinue
Compress-Archive -Path "$Staging\*" -DestinationPath $ZipPath

Write-Host "==> 5/5 Compiling Inno Setup installer..."
$Iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $Iscc) {
    throw "ISCC.exe not found. Run: winget install -e --id JRSoftware.InnoSetup"
}
& $Iscc "/DMyAppVersion=$Version" "installer\mini-llm.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup build failed" }

Write-Host "==> Generating SHA256SUMS.txt..."
$Artifacts = Get-ChildItem $Dist -File | Where-Object { $_.Extension -in ".exe", ".zip" }
$Hashes = foreach ($a in $Artifacts) {
    $h = (Get-FileHash $a.FullName -Algorithm SHA256).Hash.ToLower()
    "$h  $($a.Name)"
}
$Hashes | Set-Content (Join-Path $Dist "SHA256SUMS.txt") -Encoding ASCII

Write-Host "`nDone! Artifacts ready in ${Dist}:"
Get-ChildItem $Dist -File | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length/1MB,2)}}