# From repository root, use a new output directory.
# .\experiments\forecast\run.ps1 -Output outputs/forecast_repeat -Jobs 5
# Nassar et al. (2019), doi:10.5061/dryad.570pf8n. The behavioral archive is
# downloaded and verified unless already cached at data/volatile/cannon.zip.
param([string]$Output = "outputs/forecast_repeat", [int]$Jobs = 1)
$ErrorActionPreference = "Stop"

function Invoke-ForecastExperiment {
    & uv run --locked --with scipy==1.18.1 --with scikit-learn==1.10.0 python @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed ($LASTEXITCODE)" }
}

Invoke-ForecastExperiment -m intuitive_physics.forecast.train --output $Output --jobs $Jobs
Invoke-ForecastExperiment -m intuitive_physics.forecast.train --config configs/forecast_fast.toml --output "$Output/fast" --jobs $Jobs
foreach ($stage in "evaluate", "history", "probe", "retention", "online", "behavior", "personal", "residual") {
    Invoke-ForecastExperiment -m "intuitive_physics.forecast.$stage" $Output
}
Invoke-ForecastExperiment scripts/forecast_results.py $Output --dest "$Output/results"
