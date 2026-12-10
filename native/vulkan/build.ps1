[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('all', 'test', 'conformance', 'demo', 'run', 'clean')]
    [string[]]$Target = @('all'),
    [ValidateSet('Debug', 'Release', 'RelWithDebInfo')]
    [string]$Configuration = 'Release',
    [ValidateRange(1, 256)]
    [int]$Jobs = 2,
    [ValidateRange(0, 2147483647)]
    [int]$SmokeFrames = 0
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "'$Program' failed with exit code $LASTEXITCODE."
    }
}

try {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) {
        throw 'Install Visual Studio 2022 or newer (or Build Tools) with Desktop development with C++ and C++ CMake tools for Windows.'
    }
    $instances = @(& $vswhere -latest -version '[17.0,)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json | ConvertFrom-Json)
    if ($instances.Count -eq 0) {
        throw 'No Visual Studio 2022+ C++ toolchain found. Install the Desktop development with C++ workload, including a Windows SDK.'
    }
    $vs = $instances[0]
    $cmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmakeCommand) {
        $cmake = $cmakeCommand.Source
    } else {
        $cmake = Join-Path $vs.installationPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        if (-not (Test-Path $cmake)) {
            throw 'CMake not found. Install C++ CMake tools for Windows in Visual Studio Installer, or add CMake 3.24+ to PATH.'
        }
    }
    $ctest = Join-Path (Split-Path $cmake) 'ctest.exe'
    $buildDir = Join-Path $PSScriptRoot 'build\windows'
    $major = ([version]$vs.installationVersion).Major
    $lineVer = if ($vs.PSObject.Properties['catalog'] -and $vs.catalog.PSObject.Properties['productLineVersion']) {
        [string]$vs.catalog.productLineVersion
    } else {
        ''
    }
    if ($lineVer -match '^\d{4}$') {
        $year = $lineVer
    } elseif ($vs.displayName -match '\b(20\d{2})\b') {
        $year = $Matches[1]
    } else {
        $year = switch ($major) {
            17 { '2022' }
            18 { '2026' }
            default { $lineVer }
        }
    }
    $generator = "Visual Studio $major $year"

    Write-Host "Using $($vs.displayName) at $($vs.installationPath)"
    Invoke-Checked $cmake @('-S', $PSScriptRoot, '-B', $buildDir, '-G', $generator, '-A', 'x64',
        "-DCMAKE_GENERATOR_INSTANCE=$($vs.installationPath)")

    foreach ($action in $Target) {
        if ($action -eq 'clean') {
            Invoke-Checked $cmake @('--build', $buildDir, '--config', $Configuration, '--target', 'clean')
            continue
        }
        $buildArgs = @('--build', $buildDir, '--config', $Configuration, '--parallel', "$Jobs")
        switch ($action) {
            'test' { $buildArgs += @('--target', 'test_parity_vulkan') }
            'conformance' { $buildArgs += @('--target', 'conformance_vulkan') }
            'demo' { $buildArgs += @('--target', 'demo_vulkan') }
            'run'  { $buildArgs += @('--target', 'bench_vulkan') }
        }
        Invoke-Checked $cmake $buildArgs
        $weights = Join-Path $PSScriptRoot '..\..\weights\tiny_nedo_v3_w32.f16.bin'
        $spv = Join-Path $buildDir 'shaders'
        $binDir = Join-Path $buildDir "bin\$Configuration"
        switch ($action) {
            'test' {
                Invoke-Checked $ctest @('--test-dir', $buildDir, '-C', $Configuration, '--output-on-failure', '--no-tests=error')
            }
            'conformance' {
                $node = Get-Command node -ErrorAction SilentlyContinue
                if (-not $node) {
                    throw 'Node.js is required for conformance scene packing and comparison. Install Node.js 20+ and add it to PATH.'
                }
                $suite = Join-Path $PSScriptRoot '..\..\conformance'
                $packs = Join-Path $suite 'out\packs'
                $results = Join-Path $buildDir 'conformance\results'
                Invoke-Checked $node.Source @((Join-Path $suite 'pack_scenes.mjs'))
                Invoke-Checked (Join-Path $binDir 'conformance_vulkan.exe') @($packs, $results, $weights, $spv)
                Invoke-Checked $node.Source @((Join-Path $suite 'compare.mjs'), '--packs', $packs,
                    '--results', $results, '--report', (Join-Path $buildDir 'conformance\report.json'),
                    '--require', 'vulkan-glsl450,vulkan-scalar_f16')
            }
            'demo' {
                $demoArgs = @('--weights', $weights, '--spv', $spv)
                if ($SmokeFrames -gt 0) { $demoArgs += @('--smoke-frames', "$SmokeFrames") }
                Push-Location $PSScriptRoot
                try {
                    Invoke-Checked (Join-Path $binDir 'demo_vulkan.exe') $demoArgs
                } finally {
                    Pop-Location
                }
            }
            'run' {
                Invoke-Checked (Join-Path $binDir 'bench_vulkan.exe') @($weights, $spv,
                    (Join-Path $buildDir 'vulkan_benchmark.json'))
            }
        }
    }
} catch {
    Write-Error $_ -ErrorAction Continue
    exit 1
}
