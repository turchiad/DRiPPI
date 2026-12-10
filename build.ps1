# Builds DRiPPI Caustics headless Vulkan 1.3 (VK_KHR_ray_query) SDS benchmark testbed (build\out\drippi_bench.exe)
# Usage: pwsh -NoProfile -ExecutionPolicy Bypass -File build.ps1 [-Clean] [-ShadersOnly]
param([switch]$Clean, [switch]$ShadersOnly)
$ErrorActionPreference = 'Stop'
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$root = $PSScriptRoot
. (Join-Path $root 'tools\vsenv.ps1')

$out = Join-Path $root 'build\out'
$obj = Join-Path $root 'build\obj'
$spvDir = Join-Path $root 'build\spv'
if ($Clean) {
  foreach ($d in $out, $obj, $spvDir) {
    if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force }
  }
}
foreach ($d in $out, $obj, $spvDir) { New-Item -ItemType Directory -Force $d | Out-Null }

# Locate Vulkan 1.3+ headers & SPIR-V-enabled DXC:
$localTools = Join-Path $root 'build\tools'
$vkCandidates = @(
  (Join-Path $localTools 'vulkan-headers\include'),
  $(if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK 'Include' })
) | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'vulkan\vulkan.h')) }
$vkInc = $vkCandidates | Select-Object -First 1
if (-not $vkInc) { throw "Vulkan headers not found. Install LunarG Vulkan SDK (set VULKAN_SDK) or stage headers at build\tools\vulkan-headers\include." }

$dxcCandidates = @(
  (Join-Path $localTools 'dxc\dxc.exe'),
  $(if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK 'Bin\dxc.exe' }),
  $(if (Get-Command dxc.exe -ErrorAction SilentlyContinue) { (Get-Command dxc.exe).Source })
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
$dxc = $dxcCandidates | Select-Object -First 1
if (-not $dxc) { throw "SPIR-V dxc.exe not found. Install LunarG Vulkan SDK or stage dxc.exe at build\tools\dxc\dxc.exe." }

function Get-MaxTicks([string[]]$paths) {
  $m = (Get-Item -LiteralPath $PSCommandPath).LastWriteTimeUtc.Ticks
  foreach ($p in $paths) {
    if (Test-Path -LiteralPath $p) {
      $t = (Get-Item -LiteralPath $p).LastWriteTimeUtc.Ticks
      if ($t -gt $m) { $m = $t }
    }
  }
  return $m
}

# 1. Compile HLSL compute/ray-query shaders -> SPIR-V (.spv)
$shaderDir = Join-Path $root 'src\shaders'
$sharedHeaders = @(
  (Join-Path $shaderDir 'common.hlsli'),
  (Join-Path $shaderDir 'scene_optics.hlsli'),
  (Join-Path $shaderDir 'drippi_core.hlsli')
)
$shaderSpecs = @(
  @{ src = 'sds_gbuf.hlsl';       entry = 'cs_eye_gbuf';        out = 'sds_gbuf.spv' },
  @{ src = 'sds_gbuf.hlsl';       entry = 'cs_eye_gbuf_simple'; out = 'sds_gbuf_simple.spv' },
  @{ src = 'sds_tile_seeds.hlsl';  entry = 'cs_tile_seeds';        out = 'sds_tile_seeds.spv' },
  @{ src = 'sds_tile_seeds.hlsl';  entry = 'cs_tile_classify';     out = 'sds_tile_classify.spv' },
  @{ src = 'sds_drippi_fast.hlsl'; entry = 'cs_fast_tile_build';   out = 'sds_fast_tile_build.spv' },
  @{ src = 'sds_drippi_fast.hlsl'; entry = 'cs_fast_tile_classify';out = 'sds_fast_tile_classify.spv' },
  @{ src = 'sds_drippi_fast.hlsl';    entry = 'cs_drippi_fast_shade';    out = 'sds_drippi_fast_shade.spv' },
  @{ src = 'sds_drippi_instant.hlsl'; entry = 'cs_instant_tile_build';   out = 'sds_instant_tile_build.spv' },
  @{ src = 'sds_drippi_instant.hlsl'; entry = 'cs_instant_tile_classify';out = 'sds_instant_tile_classify.spv' },
  @{ src = 'sds_drippi_instant.hlsl'; entry = 'cs_drippi_instant_shade'; out = 'sds_drippi_instant_shade.spv' },
  @{ src = 'sds_specpoly.hlsl';   entry = 'cs_specpoly';      out = 'sds_specpoly.spv' },
  @{ src = 'sds_drippi.hlsl';     entry = 'cs_drippi_fold';   out = 'sds_drippi_fold.spv' },
  @{ src = 'sds_drippi.hlsl';     entry = 'cs_drippi_dilate'; out = 'sds_drippi_dilate.spv' },
  @{ src = 'sds_drippi.hlsl';     entry = 'cs_drippi_shade';  out = 'sds_drippi_shade.spv' },
  @{ src = 'sds_sms.hlsl';        entry = 'cs_sms';           out = 'sds_sms.spv' },
  @{ src = 'sds_sppm.hlsl';       entry = 'cs_sppm_clear';    out = 'sds_sppm_clear.spv' },
  @{ src = 'sds_sppm.hlsl';       entry = 'cs_sppm_splat';    out = 'sds_sppm_splat.spv' },
  @{ src = 'sds_sppm.hlsl';       entry = 'cs_sppm_gather';   out = 'sds_sppm_gather.spv' },
  @{ src = 'sds_fwd_ref.hlsl';    entry = 'cs_fwd_quad_ref';  out = 'sds_fwd_quad_ref.spv' },
  @{ src = 'sds_lt_sd.hlsl';      entry = 'cs_lt_sd';         out = 'sds_lt_sd.spv' },
  @{ src = 'sds_lt_sd.hlsl';      entry = 'cs_lt_resolve';    out = 'sds_lt_resolve.spv' }
)

$compiled = 0
foreach ($s in $shaderSpecs) {
  $srcPath = Join-Path $shaderDir $s.src
  if (-not (Test-Path -LiteralPath $srcPath)) { continue }
  $dstPath = Join-Path $spvDir $s.out
  $depTicks = Get-MaxTicks (@($srcPath) + $sharedHeaders)
  if ((Test-Path -LiteralPath $dstPath) -and ((Get-Item -LiteralPath $dstPath).LastWriteTimeUtc.Ticks -ge $depTicks)) {
    continue
  }
  Write-Host "  [DXC] $($s.src) ($($s.entry)) -> $($s.out)"
  & $dxc -spirv "-fspv-target-env=vulkan1.3" -T cs_6_6 -E $s.entry -I $shaderDir -O3 -Fo $dstPath $srcPath
  if ($LASTEXITCODE -ne 0) { throw "DXC failed on $($s.src):$($s.entry)" }
  $compiled++
}
if ($ShadersOnly) {
  Write-Host "Shaders up to date ($compiled compiled) in $([math]::Round($sw.Elapsed.TotalSeconds, 2))s."
  return
}

# 2. Compile C++20 host sources -> drippi_bench.exe
$cppSrcs = @(
  'src\vk_context.cpp',
  'src\scene_builder.cpp',
  'src\renderer.cpp',
  'src\main.cpp'
) | ForEach-Object { Join-Path $root $_ } | Where-Object { Test-Path -LiteralPath $_ }

if ($cppSrcs.Count -eq 0) { throw "No C++ sources found in src\" }

$exePath = Join-Path $out 'drippi_bench.exe'
$hdrs = Get-ChildItem (Join-Path $root 'src\*.h') -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
$objs = @()
foreach ($src in $cppSrcs) {
  $base = [IO.Path]::GetFileNameWithoutExtension($src)
  $objPath = Join-Path $obj "$base.obj"
  $objs += $objPath
  $depTicks = Get-MaxTicks (@($src) + $hdrs)
  if ((Test-Path -LiteralPath $objPath) -and ((Get-Item -LiteralPath $objPath).LastWriteTimeUtc.Ticks -ge $depTicks)) {
    continue
  }
  Write-Host "  [CL]  $base.cpp"
  & cl.exe /nologo /std:c++20 /O2 /EHsc /W3 /DWIN32_LEAN_AND_MEAN /DNOMINMAX /I "$vkInc" /I "$root\src" /c $src /Fo"$objPath"
  if ($LASTEXITCODE -ne 0) { throw "cl.exe failed on $base.cpp" }
}

Write-Host "  [LINK] drippi_bench.exe"
& link.exe /nologo /OUT:"$exePath" $objs user32.lib
if ($LASTEXITCODE -ne 0) { throw "link.exe failed" }
Write-Host "Built $exePath ($compiled shaders compiled) in $([math]::Round($sw.Elapsed.TotalSeconds, 2))s."
