$ErrorActionPreference = 'Stop'

Set-Location "$PSScriptRoot\.."

docker build -t support-triage-env:local -f Dockerfile .
docker run --rm -w /app/env support-triage-env:local python -m openenv.cli validate
