$ErrorActionPreference = 'Stop'

Set-Location "$PSScriptRoot\.."

docker info *> $null

docker build -t support-triage-env:local -f Dockerfile .
docker run --rm -w /app/env support-triage-env:local python -m openenv.cli validate

$containerId = docker run -d -p 8000:8000 support-triage-env:local
try {
	if (-not $containerId) {
		throw "Failed to start validation container."
	}

	$health = $null
	for ($i = 0; $i -lt 15; $i++) {
		try {
			$health = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/health"
			if ($health) {
				break
			}
		}
		catch {
			Start-Sleep -Seconds 1
		}
	}
	if (-not $health) {
		throw "Health endpoint did not become ready in time."
	}

	$resetResponse = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/reset" -ContentType "application/json" -Body "{}"
	if (-not $resetResponse) {
		throw "Reset endpoint returned empty response."
	}

	Write-Host "Validation passed: openenv validate + health/reset smoke checks"
}
finally {
	if ($containerId) {
		docker stop $containerId | Out-Null
	}
}
