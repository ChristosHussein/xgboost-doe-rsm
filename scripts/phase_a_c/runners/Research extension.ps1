[CmdletBinding()]
param(
    [ValidateSet('Prepare', 'Start', 'Resume', 'Pause', 'Status')]
    [string]$Action = 'Status',

    [ValidateSet('cpu', 'cuda')]
    [string]$Device = 'cuda',

    [string]$CampaignRoot,

    [ValidateSet('pilot', 'runtime_probe')]
    [string]$Profile = 'pilot',

    [string]$BudgetLedger
)

$ErrorActionPreference = 'Stop'
$DeviceWasExplicit = $PSBoundParameters.ContainsKey('Device')
$ProfileWasExplicit = $PSBoundParameters.ContainsKey('Profile')
$BudgetWasExplicit = $PSBoundParameters.ContainsKey('BudgetLedger')
$ProjectRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
if ([string]::IsNullOrWhiteSpace($CampaignRoot)) {
    $rootName = if ($Profile -eq 'runtime_probe') { 'output/research_extension_runtime_probe' } else { 'output/research_extension_campaign' }
    $CampaignRoot = Join-Path $ProjectRoot $rootName
}
$CampaignRoot = [IO.Path]::GetFullPath($CampaignRoot)
$WorkerRoot = Join-Path $CampaignRoot 'worker'
$RunRoot = Join-Path $CampaignRoot 'run'
$LogsRoot = Join-Path $CampaignRoot 'logs'
$WorkerManifestPath = Join-Path $WorkerRoot 'worker_source_manifest.json'
$LauncherRecordPath = Join-Path $CampaignRoot 'launcher.json'
$SourceScript = Join-Path $ProjectRoot 'scripts/phase_a_c/runners/run_research_extension.py'
$SupervisorScript = Join-Path $WorkerRoot 'scripts/phase_a_c/runners/supervise_research_extension.py'
$CachePath = Join-Path $ProjectRoot 'data/regression_suite'
$RegistryPath = Join-Path $ProjectRoot 'data/prospective_final_access.json'

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function ConvertTo-WindowsArgument([string]$Value) {
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') { return $Value }
    $builder = [Text.StringBuilder]::new()
    [void]$builder.Append('"')
    $slashes = 0
    foreach ($character in $Value.ToCharArray()) {
        if ($character -eq '\') {
            $slashes++
            continue
        }
        if ($character -eq '"') {
            [void]$builder.Append(('\' * (2 * $slashes + 1)))
            [void]$builder.Append('"')
        }
        else {
            if ($slashes -gt 0) { [void]$builder.Append(('\' * $slashes)) }
            [void]$builder.Append($character)
        }
        $slashes = 0
    }
    if ($slashes -gt 0) { [void]$builder.Append(('\' * (2 * $slashes))) }
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Get-Python311 {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if (-not $launcher) { throw 'Python launcher `py` was not found. Install Python 3.11 and make `py` available.' }
    $output = & $launcher.Source -3.11 -c 'import sys; print(sys.executable)' 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.11 is unavailable: $($output -join [Environment]::NewLine)"
    }
    $python = ($output | Select-Object -Last 1).ToString().Trim()
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python 3.11 reported a missing executable: $python"
    }
    return $python
}

function Get-LiveSourceManifest([string]$Python) {
    $code = "import json,runpy,sys; d=runpy.run_path(sys.argv[1]); print(json.dumps(d['source_manifest'](),sort_keys=True))"
    $output = & $Python -c $code $SourceScript 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Could not enumerate the frozen pilot sources: $($output -join [Environment]::NewLine)"
    }
    try { return (($output -join "`n") | ConvertFrom-Json) }
    catch { throw "Python returned an invalid source manifest: $($output -join [Environment]::NewLine)" }
}

function Get-SavedSourceManifest {
    if (-not (Test-Path -LiteralPath $WorkerManifestPath -PathType Leaf)) {
        throw "Frozen worker manifest is missing: $WorkerManifestPath"
    }
    return Get-Content -LiteralPath $WorkerManifestPath -Raw | ConvertFrom-Json
}

function Assert-FrozenWorker {
    $saved = Get-SavedSourceManifest
    foreach ($entry in $saved.sources.PSObject.Properties) {
        $relative = $entry.Name.Replace('/', [IO.Path]::DirectorySeparatorChar)
        $path = Join-Path $WorkerRoot $relative
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Frozen worker source is missing: $($entry.Name)"
        }
        if ((Get-Sha256 $path) -ne [string]$entry.Value) {
            throw "Frozen worker source changed: $($entry.Name)"
        }
    }
    if (-not (Test-Path -LiteralPath $SupervisorScript -PathType Leaf)) {
        throw "Frozen supervisor is missing: $SupervisorScript"
    }
}

function Resolve-FrozenDevice {
    $saved = Get-SavedSourceManifest
    if ($saved.device -notin @('cpu', 'cuda')) {
        throw 'Frozen worker manifest has no valid device; refusing to change the frozen protocol.'
    }
    if ($DeviceWasExplicit -and $Device -ne $saved.device) {
        throw "Requested device '$Device' differs from the frozen device '$($saved.device)'. Use the frozen device or a new CampaignRoot."
    }
    $script:Device = [string]$saved.device
    $savedProfile = if ($saved.profile) { [string]$saved.profile } else { 'pilot' }
    if ($ProfileWasExplicit -and $Profile -ne $savedProfile) { throw 'Requested profile differs from frozen profile.' }
    $script:Profile = $savedProfile
    $savedLedger = if ($saved.budget_ledger) { [string]$saved.budget_ledger } else { '' }
    if ($BudgetWasExplicit -and [IO.Path]::GetFullPath($BudgetLedger) -ne $savedLedger) { throw 'Requested budget ledger differs from frozen ledger.' }
    $script:BudgetLedger = $savedLedger
}

function Freeze-Worker([string]$Python) {
    if (Test-Path -LiteralPath $WorkerManifestPath -PathType Leaf) {
        Assert-FrozenWorker
        Resolve-FrozenDevice
        return
    }
    if (Test-Path -LiteralPath $WorkerRoot) {
        $remaining = @(Get-ChildItem -LiteralPath $WorkerRoot -Force)
        if ($remaining.Count -gt 0) { throw "Worker directory exists without its manifest; refusing to replace it: $WorkerRoot" }
    }
    $sources = Get-LiveSourceManifest $Python
    New-Item -ItemType Directory -Path $WorkerRoot -Force | Out-Null
    $expected = [ordered]@{}
    foreach ($entry in $sources.PSObject.Properties) {
        $relative = $entry.Name.Replace('/', [IO.Path]::DirectorySeparatorChar)
        $source = Join-Path $ProjectRoot $relative
        $destination = Join-Path $WorkerRoot $relative
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Source disappeared during worker freeze: $($entry.Name)"
        }
        $parent = Split-Path -Parent $destination
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
        Copy-Item -LiteralPath $source -Destination $destination
        $actual = Get-Sha256 $destination
        if ($actual -ne [string]$entry.Value) {
            throw "Source changed while freezing the worker: $($entry.Name)"
        }
        $expected[$entry.Name] = $actual
    }
    $manifest = [ordered]@{
        schema = 'research-extension-worker-v1'
        frozen_at_utc = [DateTime]::UtcNow.ToString('o')
        device = $Device
        profile = $Profile
        budget_ledger = $BudgetLedger
        sources = $expected
    }
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $WorkerManifestPath -Encoding UTF8
    Assert-FrozenWorker
}

function Get-RunStatus {
    $statusPath = Join-Path $RunRoot 'status.json'
    if (Test-Path -LiteralPath $statusPath -PathType Leaf) {
        return Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    }
    return $null
}

function Get-LauncherRecord {
    if (Test-Path -LiteralPath $LauncherRecordPath -PathType Leaf) {
        return Get-Content -LiteralPath $LauncherRecordPath -Raw | ConvertFrom-Json
    }
    return $null
}

function Invoke-FrozenControl([string]$Control) {
    Assert-FrozenWorker
    $python = Get-Python311
    $output = & $python $SupervisorScript '--control' $Control '--output-dir' $RunRoot 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Frozen supervisor control '$Control' failed: $($output -join [Environment]::NewLine)"
    }
    return ($output -join [Environment]::NewLine)
}

function Start-FrozenSupervisor([string]$Python, [string]$Through, [string[]]$ExtraArguments) {
    Assert-FrozenWorker
    New-Item -ItemType Directory -Path $RunRoot -Force | Out-Null
    New-Item -ItemType Directory -Path $LogsRoot -Force | Out-Null
    $env:OMP_NUM_THREADS = '4'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:NUMEXPR_NUM_THREADS = '1'
    $arguments = @($SupervisorScript, '--mode', 'pilot', '--through', $Through) + $ExtraArguments
    if ($Profile -ne 'pilot') { $arguments += @('--profile', $Profile) }
    if ($BudgetLedger) { $arguments += @('--budget-ledger', $BudgetLedger) }
    $arguments += @(
        '--device', $Device,
        '--cache', $CachePath,
        '--access-registry', $RegistryPath,
        '--output-dir', $RunRoot
    )
    $commandLine = (($arguments | ForEach-Object { ConvertTo-WindowsArgument ([string]$_) }) -join ' ')
    $logId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '-' + [guid]::NewGuid().ToString('N')
    $stdout = Join-Path $LogsRoot "supervisor-$logId.stdout.log"
    $stderr = Join-Path $LogsRoot "supervisor-$logId.stderr.log"
    $process = Start-Process -FilePath $Python -ArgumentList $commandLine -WorkingDirectory $WorkerRoot `
        -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $record = [ordered]@{
        pid = $process.Id
        process_name = $process.ProcessName
        process_start_time_utc = $process.StartTime.ToUniversalTime().ToString('o')
        command = ('"' + $Python + '" ' + $commandLine)
        started_at_utc = [DateTime]::UtcNow.ToString('o')
        action = $Action
        device = $Device
        download = ($ExtraArguments -contains '--download')
        worker_root = $WorkerRoot
        run_root = $RunRoot
        stdout_log = $stdout
        stderr_log = $stderr
    }
    $record | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $LauncherRecordPath -Encoding UTF8
    [pscustomobject]$record
}

function Invoke-Status {
    $savedRecord = Get-LauncherRecord
    $supervisorStatus = $null
    if (Test-Path -LiteralPath $SupervisorScript -PathType Leaf) {
        $supervisorStatus = Invoke-FrozenControl 'status' | ConvertFrom-Json
    }
    $processState = 'unknown'
    if ($savedRecord -and $savedRecord.pid) {
        $process = Get-Process -Id ([int]$savedRecord.pid) -ErrorAction SilentlyContinue
        if (-not $process) { $processState = 'stopped' }
        elseif ($savedRecord.process_name -and $savedRecord.process_start_time_utc) {
            try {
                $savedStart = [DateTime]::Parse([string]$savedRecord.process_start_time_utc).ToUniversalTime()
                $actualStart = $process.StartTime.ToUniversalTime()
                if ($process.ProcessName -eq [string]$savedRecord.process_name -and
                    [Math]::Abs(($actualStart - $savedStart).TotalSeconds) -lt 1) {
                    $processState = 'running'
                }
            }
            catch { $processState = 'unknown' }
        }
    }
    [pscustomobject]@{
        campaign_root = $CampaignRoot
        worker_root = $WorkerRoot
        run_root = $RunRoot
        supervisor_process_state = $processState
        supervisor_process_alive = ($processState -eq 'running')
        launcher = $savedRecord
        supervisor = $supervisorStatus
    }
}

switch ($Action) {
    'Status' {
        Invoke-Status
    }
    'Pause' {
        Invoke-FrozenControl 'pause'
    }
    'Prepare' {
        $current = Get-RunStatus
        if ($current) { throw 'Prepare has an existing run state. Use Resume or choose a new CampaignRoot.' }
        if ((Test-Path -LiteralPath $RunRoot) -and @(Get-ChildItem -LiteralPath $RunRoot -Force).Count -gt 0) {
            throw "The supervisor run directory must be empty for Prepare: $RunRoot"
        }
        if ($Profile -eq 'runtime_probe' -and -not $BudgetLedger) {
            $BudgetLedger = Join-Path $ProjectRoot 'output/research_extension_campaign/run/active_time_budget.json'
        }
        if ($BudgetLedger) { $BudgetLedger = [IO.Path]::GetFullPath($BudgetLedger) }
        $python = Get-Python311
        Freeze-Worker $python
        Start-FrozenSupervisor $python 'prepare' @('--download')
    }
    'Start' {
        Assert-FrozenWorker
        Resolve-FrozenDevice
        $current = Get-RunStatus
        if (-not $current -or @($current.completed_stages) -notcontains 'prepare') {
            throw 'Run Prepare first, then Start the pilot.'
        }
        $python = Get-Python311
        Start-FrozenSupervisor $python 'verify' @('--resume')
    }
    'Resume' {
        Assert-FrozenWorker
        Resolve-FrozenDevice
        $current = Get-RunStatus
        if (-not $current) { throw 'No supervisor run exists to resume.' }
        $extra = @('--resume', '--resume-paused')
        if (@($current.completed_stages) -notcontains 'prepare' -and (Get-LauncherRecord).download) {
            $extra += '--download'
        }
        $python = Get-Python311
        Start-FrozenSupervisor $python 'verify' $extra
    }
}
