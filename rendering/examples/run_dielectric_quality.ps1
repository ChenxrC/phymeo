param(
    [Parameter(Mandatory=$true)][string]$BaselineDirectory,
    [Parameter(Mandatory=$true)][string]$CandidateLibrary,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [int]$DeviceIndex=1,
    [switch]$BaselineOnly,
    [switch]$SkipBaseline,
    [switch]$MotionOnly,
    [switch]$IncludeMotion
)
# Run only inside the explicitly assigned GPU slot. Each variant is a fresh
# process so old Python/ABI and new DLLs cannot contaminate one another.
$ErrorActionPreference='Stop'
if ($BaselineOnly -and $SkipBaseline) { throw 'BaselineOnly and SkipBaseline are mutually exclusive' }
if ($BaselineOnly -and $MotionOnly) { throw 'BaselineOnly and MotionOnly are mutually exclusive' }
if ($MotionOnly) { $IncludeMotion=$true }
$taskPreviousPythonPath=$env:PYTHONPATH
$taskPreviousBytecode=$env:PYTHONDONTWRITEBYTECODE
$taskCapture=Join-Path $PSScriptRoot 'capture_dielectric_quality.py'
$taskAnalyze=Join-Path $PSScriptRoot 'analyze_dielectric_quality.py'
$taskNewSource=(Resolve-Path (Join-Path $PSScriptRoot '../src')).Path
$taskOldSource=(Resolve-Path (Join-Path $BaselineDirectory 'source/rendering/src')).Path
$taskOldLibrary=(Resolve-Path (Join-Path $BaselineDirectory 'binary/phymeo_native.dll')).Path
$taskCases='opaque-edge,opaque-full,opaque-empty,prism,sphere-low'
$taskVariants=@(
    @{label='old';camera=1;paths=64;smooth=$false;legacy=$true;seeds='0,7,19,42';scenes=$taskCases},
    @{label='compatible';camera=1;paths=64;smooth=$false;legacy=$false;seeds='0,7,19,42';scenes=$taskCases},
    @{label='aa';camera=4;paths=16;smooth=$false;legacy=$false;seeds='0,7,19,42';scenes=$taskCases},
    @{label='normals';camera=1;paths=64;smooth=$true;legacy=$false;seeds='0,7,19,42';scenes=$taskCases},
    @{label='combined';camera=4;paths=16;smooth=$true;legacy=$false;seeds='0,7,19,42';scenes=$taskCases},
    @{label='reference';camera=64;paths=4;smooth=$true;legacy=$false;seeds='0,7,19,42,59,71,83,97';scenes='sphere-high'}
)
if ($BaselineOnly) { $taskVariants=@($taskVariants[0]) }
try {
    $env:PYTHONDONTWRITEBYTECODE='1'
    foreach ($taskVariant in $taskVariants) {
        if ($MotionOnly) { continue }
        if ($SkipBaseline -and $taskVariant.legacy) { continue }
        $env:PYTHONPATH=if ($taskVariant.legacy) {$taskOldSource} else {$taskNewSource}
        $taskLibrary=if ($taskVariant.legacy) {$taskOldLibrary} else {$CandidateLibrary}
        $taskArguments=@($taskCapture,'--library',$taskLibrary,'--output',$OutputDirectory,
            '--label',$taskVariant.label,'--camera-samples',[string]$taskVariant.camera,
            '--transport-samples',[string]$taskVariant.paths,'--seeds',$taskVariant.seeds,
            '--scenes',$taskVariant.scenes,'--device-index',[string]$DeviceIndex)
        if ($taskVariant.smooth) {$taskArguments+='--smooth-normals'}
        if ($taskVariant.legacy) {$taskArguments+='--legacy'}
        & python @taskArguments
        if ($LASTEXITCODE -ne 0) {throw "Capture variant failed: $($taskVariant.label)"}
    }
    if (-not $BaselineOnly -and -not $MotionOnly) {
        $env:PYTHONPATH=$taskNewSource
        & python $taskAnalyze --captures $OutputDirectory --output (Join-Path $OutputDirectory 'quality-metrics.json')
        if ($LASTEXITCODE -ne 0) {throw 'Static quality analysis failed'}
    }
    if ($IncludeMotion -and -not $BaselineOnly) {
        $taskMotion=Join-Path $OutputDirectory 'motion'
        foreach ($taskVariant in @($taskVariants[0],$taskVariants[4],$taskVariants[5])) {
            $env:PYTHONPATH=if ($taskVariant.legacy) {$taskOldSource} else {$taskNewSource}
            $taskLibrary=if ($taskVariant.legacy) {$taskOldLibrary} else {$CandidateLibrary}
            $taskScene=if ($taskVariant.label -eq 'reference') {'sphere-high'} else {'sphere-low'}
            $taskArguments=@($taskCapture,'--library',$taskLibrary,'--output',$taskMotion,
                '--label',$taskVariant.label,'--camera-samples',[string]$taskVariant.camera,
                '--transport-samples',[string]$taskVariant.paths,'--seeds',$taskVariant.seeds,
                '--scenes',$taskScene,'--frames','8','--camera-step','0.002','--device-index',[string]$DeviceIndex)
            if ($taskVariant.smooth) {$taskArguments+='--smooth-normals'}
            if ($taskVariant.legacy) {$taskArguments+='--legacy'}
            & python @taskArguments
            if ($LASTEXITCODE -ne 0) {throw "Motion variant failed: $($taskVariant.label)"}
        }
        $env:PYTHONPATH=$taskNewSource
        & python $taskAnalyze --captures $taskMotion --output (Join-Path $taskMotion 'quality-metrics.json')
        if ($LASTEXITCODE -ne 0) {throw 'Matched-motion quality analysis failed'}
    }
} finally {
    $env:PYTHONPATH=$taskPreviousPythonPath
    $env:PYTHONDONTWRITEBYTECODE=$taskPreviousBytecode
}
