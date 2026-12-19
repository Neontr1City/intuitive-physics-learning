# Run in repository root with a fresh output directory.
# .\experiments\transfer\run.ps1 -Output outputs/transfer_repeat -Jobs 5
# -IncludeHistory also repeats the separate order-of-slides experiment.
param([string]$Output = "outputs/transfer_repeat", [int]$Jobs = 1,
      [switch]$IncludeHistory, [string]$Forecast = "outputs/forecast")
$ErrorActionPreference = "Stop"

function Invoke-TransferExperiment {
    & uv run --locked python @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed ($LASTEXITCODE)" }
}

foreach ($name in "transfer", "revision", "grouped", "entity_node") {
    $folder = if ($name -eq "entity_node") { "entity" } else { $name }
    Invoke-TransferExperiment -m intuitive_physics.transfer.train --config "configs/$name.toml" --output "$Output/$folder" --jobs $Jobs
}
Invoke-TransferExperiment -m intuitive_physics.transfer.evaluate "$Output/transfer"
Invoke-TransferExperiment -m intuitive_physics.transfer.revision "$Output/revision" "$Output/transfer"
Invoke-TransferExperiment -m intuitive_physics.transfer.order "$Output/revision"
Invoke-TransferExperiment -m intuitive_physics.transfer.compare "$Output/grouped" "$Output/revision"
Invoke-TransferExperiment -m intuitive_physics.transfer.compare "$Output/entity" "$Output/revision" --pooled "$Output/grouped"
Invoke-TransferExperiment -m intuitive_physics.transfer.audit "$Output/entity" "$Output/revision"

if ($IncludeHistory) {
    if (-not (Test-Path "$Forecast/config.json")) {
        Invoke-TransferExperiment -m intuitive_physics.forecast.train --output $Forecast --jobs $Jobs
    }
    if (-not (Test-Path "$Forecast/fast/config.json")) {
        Invoke-TransferExperiment -m intuitive_physics.forecast.train --config configs/forecast_fast.toml --output "$Forecast/fast" --jobs $Jobs
    }
    Invoke-TransferExperiment -m intuitive_physics.surprise.train --output "$Output/history" --jobs $Jobs
    Invoke-TransferExperiment -m intuitive_physics.surprise.evaluate "$Output/history" --forecast $Forecast
}
Invoke-TransferExperiment scripts/transfer_results.py $Output --dest "$Output/results"
