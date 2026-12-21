# Runs the tigr_nn checks: dependency direction, no finalizers, interpreter, strict native
# windows-x64 (with the binary's own SHA-256 passed in as probe evidence), leak gate,
# optional execution in WSL, and Android build-only gates.
param(
    [string]$Daomai = 'daomai',
    [string]$Tensor = '',
    [string]$Compute = '',
    [string]$Commit = 'bbda5f51114ddeaa243a00de9cf9b83ccb71ca17',
    [string]$RuntimeRoot = '',
    [string]$LinuxDistro = '',
    [switch]$SkipArm
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$parent = Split-Path -Parent $root
if ($Tensor -eq '') { $Tensor = Join-Path $parent 'tigr_tensor' }
if ($Compute -eq '') { $Compute = Join-Path $parent 'tigr_compute' }
$out = Join-Path $root 'out'
New-Item -ItemType Directory -Force $out | Out-Null
$fail = 0
function Check([string]$name, [bool]$ok) {
    if ($ok) { Write-Host "ok   $name" } else { Write-Host "FAIL $name"; $script:fail++ }
}
$paths = @('--path', '.', '--path', $Tensor, '--path', $Compute)
if ($RuntimeRoot -ne '') { $paths += @('--path', $RuntimeRoot) }

# Dependency direction: nn imports tensor and compute; neither imports nn.
$reverse = Select-String -Path (Join-Path $Tensor 'tensor\*.tg'), (Join-Path $Compute 'compute\*.tg') -Pattern '^\s*(from|import)\s+nn\b'
Check 'tensor and compute do not import nn' ($null -eq $reverse)
$ft = Select-String -Path (Join-Path $root 'nn\*.tg') -Pattern '^\s*from\s+tensor\s+import'
$fc = Select-String -Path (Join-Path $root 'nn\*.tg') -Pattern '^\s*from\s+compute\s+import'
Check 'nn imports tensor and compute' ($null -ne $ft -and $null -ne $fc)
$dels = Select-String -Path (Join-Path $root 'nn\*.tg'), (Join-Path $root 'tests\*.tg') -Pattern '__del__'
Check 'no __del__ in nn or tests' ($null -eq $dels)

& $Daomai run @paths --strict --no-cache tests/test_nn.tg | Out-Host
Check 'interpreter tests' ($LASTEXITCODE -eq 0)

& $Daomai build tests/test_nn.tg @paths --strict --no-cache -o "$out\test_nn.exe" --target windows-x64 | Out-Host
Check 'native build' ($LASTEXITCODE -eq 0)
if ($LASTEXITCODE -ne 0) { exit 1 }
$sha = (Get-FileHash "$out\test_nn.exe" -Algorithm SHA256).Hash.ToLower()
Write-Host "test_nn.exe sha256 $sha"
& "$out\test_nn.exe" $sha $Commit | Tee-Object -FilePath "$out\native_run.txt" | Out-Host
Check 'native tests (with artifact evidence)' ($LASTEXITCODE -eq 0)
$line = (Select-String -Path "$out\native_run.txt" -Pattern '^GRAD_CLAIM ').Line
if ($line) { $line.Substring(11) | Set-Content -Encoding ascii "$out\grad-claims-windows-x64.json" }
$parsed = $null
if ($line) { $parsed = (Get-Content "$out\grad-claims-windows-x64.json" -Raw) | ConvertFrom-Json }
Check 'gradient claim JSON parses and backward is VERIFIED' ($null -ne $parsed -and $parsed.backward.status -eq 'VERIFIED')

& $Daomai build tests/leak_driver.tg @paths --strict --mem-stats --no-cache -o "$out\leak.exe" --target windows-x64 | Out-Host
Check 'leak driver build' ($LASTEXITCODE -eq 0)
if ($LASTEXITCODE -ne 0) { exit 1 }
$live = @()
foreach ($n in 10, 1000) {
    # The runtime prints the mem line on stderr; cmd merges it into the captured text.
    $text = (cmd /c "`"$out\leak.exe`" $n 2>&1" | Out-String)
    Write-Host $text.Trim()
    if ($LASTEXITCODE -eq 0 -and $text -match 'live=(\d+)') { $live += [int]$Matches[1] } else { $live += -1 }
}
Check 'leak gate (live blocks equal for 10 and 1000 training steps)' ($live[0] -ge 0 -and $live[0] -eq $live[1])

if ($LinuxDistro -ne '') {
    $arch = & wsl -d $LinuxDistro -- uname -m
    if ($LASTEXITCODE -ne 0 -or $arch -ne 'x86_64') { throw 'Linux gate needs an x86_64 WSL distro' }
    $linux = Join-Path $out 'test_nn-linux-x64'
    & $Daomai build tests/test_nn.tg @paths --strict --no-cache --target linux-x64 -o $linux | Out-Host
    Check 'Linux x64 build' ($LASTEXITCODE -eq 0)
    if ($LASTEXITCODE -ne 0) { exit 1 }
    $linuxSha = (Get-FileHash $linux -Algorithm SHA256).Hash.ToLower()
    Write-Host "test_nn-linux-x64 sha256 $linuxSha"
    $wslPath = & wsl -d $LinuxDistro -- wslpath -a ($linux.Replace('\', '/'))
    if ($LASTEXITCODE -ne 0) { throw 'WSL could not resolve the Linux test executable' }
    & wsl -d $LinuxDistro -- $wslPath | Out-Host
    Check 'Linux x64 native tests' ($LASTEXITCODE -eq 0)
}

if (-not $SkipArm) {
    foreach ($target in 'android-arm64', 'android-armv7') {
        foreach ($entry in 'test_nn', 'leak_driver') {
            & $Daomai build "tests/$entry.tg" @paths --strict --no-cache --target $target -o "$out\$entry-$target" | Out-Host
            Check "ARM-BUILD-GATE $entry $target" ($LASTEXITCODE -eq 0)
        }
    }
}

if ($fail -gt 0) { Write-Host "FAILED: $fail check(s)"; exit 1 }
Write-Host 'all checks passed'
