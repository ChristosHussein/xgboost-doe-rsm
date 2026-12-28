[CmdletBinding()]
param(
    [ValidateSet('Prepare', 'Start', 'Resume', 'Pause', 'Status')]
    [string]$Action = 'Status',

    [string]$CampaignRoot,

    [string]$ProtocolFile,

    [ValidateSet('prepare', 'search', 'timed', 'responses', 'baselines', 'main_assess', 'refit', 'timing', 'readiness', 'final_and_analyze')]
    [string]$Through = 'readiness',

    [string]$BudgetLedger
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
if ([string]::IsNullOrWhiteSpace($CampaignRoot)) {
    $CampaignRoot = Join-Path $ProjectRoot 'output/research_extension_main'
}
$CampaignRoot = [IO.Path]::GetFullPath($CampaignRoot)
$WorkerRoot = Join-Path $CampaignRoot 'worker'
$RunRoot = Join-Path $CampaignRoot 'run'
$LogsRoot = Join-Path $CampaignRoot 'logs'
$WorkerManifestPath = Join-Path $WorkerRoot 'worker_source_manifest.json'
$FrozenProtocolPath = Join-Path $WorkerRoot 'frozen_protocol.json'
$LauncherRecordPath = Join-Path $CampaignRoot 'launcher.json'
$SourceScript = Join-Path $ProjectRoot 'scripts/phase_a_c/runners/run_research_extension_main.py'
$SupervisorScript = Join-Path $WorkerRoot 'scripts/phase_a_c/runners/supervise_research_extension_main.py'
$CachePath = Join-Path $ProjectRoot 'data/regression_suite'
$RegistryPath = Join-Path $ProjectRoot 'data/prospective_final_access.json'

function Write-Utf8NoBom([string]$Path, [string]$Content) {
    $parent = Split-Path -Parent $Path
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    [System.IO.File]::WriteAllText($Path, $Content, [System.Text.UTF8Encoding]::new($false))
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function ConvertTo-WindowsArgument([string]$Value) {
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') { return $Value }
    $builder = [Text.StringBuilder]::new()
    [void]$builder.Append('"')
    $slashes = 0
    foreach ($c in $Value.ToCharArray()) {
        if ($c -eq '\') { $slashes++; continue }
        if ($c -eq '"') { [void]$builder.Append(('\' * (2 * $slashes + 1))); [void]$builder.Append('"') }
        else { if ($slashes -gt 0) { [void]$builder.Append(('\' * $slashes)) }; [void]$builder.Append($c) }
        $slashes = 0
    }
    if ($slashes -gt 0) { [void]$builder.Append(('\' * (2 * $slashes))) }
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Get-Python311 {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if (-not $launcher) { throw 'Python launcher `py` was not found.' }
    $output = & $launcher.Source -3.11 -c 'import sys; print(sys.executable)' 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11 unavailable: $($output -join [Environment]::NewLine)" }
    return ($output | Select-Object -Last 1).ToString().Trim()
}

function Get-LiveSourceManifest([string]$Python) {
    $code = "import json,runpy,sys; d=runpy.run_path(sys.argv[1]); print(json.dumps(d['source_manifest'](),sort_keys=True))"
    $output = & $Python -c $code $SourceScript 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Could not enumerate frozen sources: $($output -join [Environment]::NewLine)" }
    return (($output -join "`n") | ConvertFrom-Json)
}

function Assert-FrozenWorker {
    if (-not (Test-Path -LiteralPath $WorkerManifestPath -PathType Leaf)) {
        throw "Frozen worker manifest is missing: $WorkerManifestPath"
    }
    $saved = Get-Content -LiteralPath $WorkerManifestPath -Raw | ConvertFrom-Json
    foreach ($entry in $saved.sources.PSObject.Properties) {
        $path = Join-Path $WorkerRoot ($entry.Name.Replace('/', [IO.Path]::DirectorySeparatorChar))
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Frozen source missing: $($entry.Name)" }
        if ((Get-Sha256 $path) -ne [string]$entry.Value) { throw "Frozen source changed: $($entry.Name)" }
    }
    if ((Get-Sha256 $FrozenProtocolPath) -ne [string]$saved.protocol_sha256) {
        throw 'Frozen protocol file changed!'
    }
    if (-not [string]::IsNullOrWhiteSpace($saved.budget_ledger)) {
        $script:BudgetLedger = [string]$saved.budget_ledger
    }
}

function Freeze-Worker([string]$Python) {
    if (Test-Path -LiteralPath $WorkerManifestPath -PathType Leaf) {
        Assert-FrozenWorker
        return
    }
    if ([string]::IsNullOrWhiteSpace($ProtocolFile) -or -not (Test-Path -LiteralPath $ProtocolFile -PathType Leaf)) {
        throw 'Prepare requires a valid -ProtocolFile JSON.'
    }
    $sources = Get-LiveSourceManifest $Python
    New-Item -ItemType Directory -Path $WorkerRoot -Force | Out-Null
    $expected = [ordered]@{}
    foreach ($entry in $sources.PSObject.Properties) {
        $rel = $entry.Name.Replace('/', [IO.Path]::DirectorySeparatorChar)
        $src = Join-Path $ProjectRoot $rel
        $dst = Join-Path $WorkerRoot $rel
        New-Item -ItemType Directory -Path (Split-Path -Parent $dst) -Force | Out-Null
        Copy-Item -LiteralPath $src -Destination $dst
        $expected[$entry.Name] = Get-Sha256 $dst
    }
    Copy-Item -LiteralPath ([IO.Path]::GetFullPath($ProtocolFile)) -Destination $FrozenProtocolPath
    $manifest = [ordered]@{
        schema = 'research-extension-main-worker-v1'
        frozen_at_utc = [DateTime]::UtcNow.ToString('o')
        protocol_sha256 = Get-Sha256 $FrozenProtocolPath
        budget_ledger = $BudgetLedger
        sources = $expected
    }
    Write-Utf8NoBom $WorkerManifestPath ($manifest | ConvertTo-Json -Depth 8)
    Assert-FrozenWorker
}

function Start-FrozenSupervisor([string]$Python, [string]$TargetStage, [string[]]$ExtraArgs) {
    Assert-FrozenWorker
    New-Item -ItemType Directory -Path $RunRoot -Force | Out-Null
    New-Item -ItemType Directory -Path $LogsRoot -Force | Out-Null
    $env:OMP_NUM_THREADS = '4'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:NUMEXPR_NUM_THREADS = '1'
    $arguments = @(
        $SupervisorScript,
        '--protocol-file', $FrozenProtocolPath,
        '--through', $TargetStage,
        '--cache', $CachePath,
        '--access-registry', $RegistryPath,
        '--output-dir', $RunRoot
    ) + $ExtraArgs
    if ($BudgetLedger) { $arguments += @('--budget-ledger', $BudgetLedger) }
    $cmdLine = (($arguments | ForEach-Object { ConvertTo-WindowsArgument ([string]$_) }) -join ' ')
    $logId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '-' + [guid]::NewGuid().ToString('N')
    $stdout = Join-Path $LogsRoot "supervisor-$logId.stdout.log"
    $stderr = Join-Path $LogsRoot "supervisor-$logId.stderr.log"
    $proc = Start-Process -FilePath $Python -ArgumentList $cmdLine -WorkingDirectory $WorkerRoot `
        -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $rec = [ordered]@{
        pid = $proc.Id
        process_name = $proc.ProcessName
        started_at_utc = [DateTime]::UtcNow.ToString('o')
        action = $Action
        through = $TargetStage
        worker_root = $WorkerRoot
        run_root = $RunRoot
        stdout_log = $stdout
        stderr_log = $stderr
    }
    Write-Utf8NoBom $LauncherRecordPath ($rec | ConvertTo-Json -Depth 6)
    [pscustomobject]$rec
}

switch ($Action) {
    'Status' {
        Assert-FrozenWorker
        $python = Get-Python311
        & $python $SupervisorScript '--control' 'status' '--output-dir' $RunRoot
    }
    'Pause' {
        Assert-FrozenWorker
        $python = Get-Python311
        & $python $SupervisorScript '--control' 'pause' '--output-dir' $RunRoot
    }
    'Prepare' {
        if (-not $BudgetLedger) {
            $BudgetLedger = Join-Path $ProjectRoot 'output/research_extension_campaign/run/active_time_budget.json'
        }
        $BudgetLedger = [IO.Path]::GetFullPath($BudgetLedger)
        $python = Get-Python311
        Freeze-Worker $python
        Start-FrozenSupervisor $python 'prepare' @()
    }
    'Start' {
        Assert-FrozenWorker
        $python = Get-Python311
        Start-FrozenSupervisor $python $Through @('--resume')
    }
    'Resume' {
        Assert-FrozenWorker
        $python = Get-Python311
        Start-FrozenSupervisor $python $Through @('--resume', '--resume-paused')
    }
}
