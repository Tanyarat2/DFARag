param(
    [string]$OutputDir,
    [string]$Model = 'openai/gpt-6-luna',
    [string]$BaselineDir,
    [ValidateRange(1, 100)][int]$MaxQuestions = 6
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Push-Location -LiteralPath $projectRoot
try {
    if (-not $OutputDir) {
        $runId = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0, 8)
        $OutputDir = "outputs/question_generation/b2_followup_v3_q${MaxQuestions}_$runId"
    }
    Write-Host "Run folder: $OutputDir"
    Write-Host "Resume this run with: & .\Question_generation\B2\run_pilot.ps1 -OutputDir '$OutputDir' -Model '$Model' -MaxQuestions $MaxQuestions"

    & python -B -m Question_generation.B2.saved_context --pilot Failure_data --interview-version v3 --max-questions $MaxQuestions --output-dir $OutputDir --model $Model --review-model $Model --answer-model $Model --reasoning-effort low
    if ($LASTEXITCODE -ne 0) {
        throw 'Generation failed. Check the error above. Classification was not started.'
    }

    $selection = Get-Content -LiteralPath (Join-Path $OutputDir 'selection.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $incomplete = @()
    for ($index = 0; $index -lt $selection.selection.Count; $index++) {
        $caseNumber = $index + 1
        $recordPath = Join-Path $OutputDir ('cases/case_{0:D3}/diagnostic_results.json' -f $caseNumber)
        if (-not (Test-Path -LiteralPath $recordPath)) {
            $incomplete += $caseNumber
            continue
        }
        $records = @(Get-Content -LiteralPath $recordPath -Raw -Encoding UTF8 | ConvertFrom-Json)
        $record = @($records | Where-Object { $_.query_id -eq $selection.selection[$index].query_id })
        if ($record.Count -ne 1 -or $record[0].status -ne 'complete' -or $record[0].diagnostics_partial -or @($record[0].turns).Count -eq 0) {
            $incomplete += $caseNumber
        }
    }
    if ($incomplete.Count -gt 0) {
        throw "Interviews incomplete or without answers in cases $($incomplete -join ', '). Classification was not started."
    }

    $baselineArgs = @()
    if ($BaselineDir) {
        $baselineArgs = @('--reuse-b0-from', $BaselineDir)
    }
    & python -B -m Question_generation.B2.classify_saved_context --output-dir $OutputDir --engine mesec --condition b2 --model $Model @baselineArgs
    if ($LASTEXITCODE -ne 0) {
        throw 'Classification failed. Resume using the run folder printed above.'
    }
    & python -B -m Question_generation.B2.evaluate_saved_context --output-dir $OutputDir
    if ($LASTEXITCODE -ne 0) {
        throw 'Evaluation failed. Saved classifier results remain available.'
    }
    Write-Host "Completed. Viewer port 8773; select $OutputDir."
}
finally {
    Pop-Location
}
