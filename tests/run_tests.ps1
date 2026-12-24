# Runs the tigr_nn checks: dependency direction, no finalizers, interpreter, strict native
# host x64 (Windows or Linux, with the binary's own SHA-256 passed in as probe evidence), leak gate,
# optional execution in WSL, and Android build-only gates.
param(
    [string]$Daomai = 'daomai',
    [string]$Tensor = '',
    [string]$Compute = '',
    [string]$Commit = '5f7ce8de068c6b6fd8d987b7be6a6a1393e9342c',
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
# The native gates build for and execute on the host: windows-x64, or linux-x64 elsewhere
# ($env:OS is set only on Windows, in Windows PowerShell 5.1 and pwsh alike).
$onWindows = $env:OS -eq 'Windows_NT'
$hostTarget = if ($onWindows) { 'windows-x64' } else { 'linux-x64' }
$exe = if ($onWindows) { '.exe' } else { '' }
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

$test = Join-Path $out "test_nn$exe"
& $Daomai build tests/test_nn.tg @paths --strict --no-cache -o $test --target $hostTarget | Out-Host
Check 'native build' ($LASTEXITCODE -eq 0)
if ($LASTEXITCODE -ne 0) { exit 1 }
$sha = (Get-FileHash $test -Algorithm SHA256).Hash.ToLower()
Write-Host "test_nn$exe sha256 $sha"
$run = Join-Path $out 'native_run.txt'
# A binary that fails to start must not inherit the build's exit code.
$global:LASTEXITCODE = -1
& $test $sha $Commit | Tee-Object -FilePath $run | Out-Host
Check 'native tests (with artifact evidence)' ($LASTEXITCODE -eq 0)
$line = (Select-String -Path $run -Pattern '^GRAD_CLAIM ').Line
$claims = Join-Path $out "grad-claims-$hostTarget.json"
if ($line) { $line.Substring(11) | Set-Content -Encoding ascii $claims }
$parsed = $null
if ($line) { $parsed = (Get-Content $claims -Raw) | ConvertFrom-Json }
Check 'gradient claim JSON parses and backward is VERIFIED' ($null -ne $parsed -and $parsed.backward.status -eq 'VERIFIED')

$leak = Join-Path $out "leak$exe"
& $Daomai build tests/leak_driver.tg @paths --strict --mem-stats --no-cache -o $leak --target $hostTarget | Out-Host
Check 'leak driver build' ($LASTEXITCODE -eq 0)
if ($LASTEXITCODE -ne 0) { exit 1 }
$live = @()
$released = $true
foreach ($n in 10, 1000) {
    $global:LASTEXITCODE = -1
    if ($onWindows) {
        # The runtime prints the mem line on stderr; cmd merges it into the captured text.
        $text = (cmd /c "`"$leak`" $n 2>&1" | Out-String)
    } else {
        $text = (& $leak $n | Out-String)
    }
    $code = $LASTEXITCODE
    Write-Host $text.Trim()
    if ($code -ne 0 -or $text -notmatch 'open_tensors 0 open_buffers 0') { $released = $false }
    if ($code -eq 0 -and $text -match 'live=(\d+)') { $live += [int]$Matches[1] } else { $live += -1 }
}
Check 'leak driver closes every tensor and buffer after 10 and 1000 rounds' $released
if ($onWindows) {
    Check 'leak gate (live blocks equal for 10 and 1000 training steps)' ($live[0] -ge 0 -and $live[0] -eq $live[1])
} else {
    # The linux-x64 back end does not implement --mem-stats, so there is no heap block count to compare.
    Write-Host 'NOT RUN heap block leak gate: it needs --mem-stats, which only windows-x64 binaries implement'
}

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
            & $Daomai build "tests/$entry.tg" @paths --strict --no-cache --target $target -o (Join-Path $out "$entry-$target") | Out-Host
            Check "ARM-BUILD-GATE $entry $target" ($LASTEXITCODE -eq 0)
        }
    }
}

if ($fail -gt 0) { Write-Host "FAILED: $fail check(s)"; exit 1 }
Write-Host 'all checks passed'
