# Run from the repository root, using a new output directory.
# .\experiments\volatile\run.ps1 -Output outputs/volatile_repeat -Jobs 5
# Public behavioral archive (Nassar, Bruckner & Frank, 2019):
# https://doi.org/10.5061/dryad.570pf8n, cannonBehavData_forDryad.zip
# Place it at data/volatile/cannon.zip to skip the automatic download.
param([string]$Output = "outputs/volatile_repeat", [int]$Jobs = 1)
$ErrorActionPreference = "Stop"

function Invoke-VolatileExperiment {
    & uv run --locked --with scipy==1.18.1 python @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed ($LASTEXITCODE)" }
}

Invoke-VolatileExperiment -m intuitive_physics.volatile.learn --output $Output --jobs $Jobs
Invoke-VolatileExperiment -m intuitive_physics.volatile.evaluate $Output
Invoke-VolatileExperiment -m intuitive_physics.volatile.memory $Output
Invoke-VolatileExperiment -m intuitive_physics.volatile.learn --config configs/volatile_unreliable.toml --output "$Output/unreliable" --jobs $Jobs
Invoke-VolatileExperiment -m intuitive_physics.volatile.mixture $Output
Invoke-VolatileExperiment -m intuitive_physics.volatile.revision $Output
Invoke-VolatileExperiment -m intuitive_physics.volatile.revision $Output --continuous
Invoke-VolatileExperiment -m intuitive_physics.volatile.discount $Output
Invoke-VolatileExperiment -m intuitive_physics.volatile.human $Output
Invoke-VolatileExperiment -m intuitive_physics.volatile.calibration $Output
Invoke-VolatileExperiment -m intuitive_physics.volatile.shift $Output
Invoke-VolatileExperiment scripts/volatile_results.py $Output --dest "$Output/results"
