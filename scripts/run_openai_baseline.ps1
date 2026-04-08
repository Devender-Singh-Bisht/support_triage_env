$ErrorActionPreference = 'Stop'

if (-not $env:OPENAI_API_KEY) {
    throw "OPENAI_API_KEY is not set. Set it in your shell before running this script."
}

if ($env:OPENAI_API_KEY -eq "YOUR_KEY") {
    throw "OPENAI_API_KEY is placeholder text 'YOUR_KEY'. Paste your real key value."
}

Set-Location "$PSScriptRoot\.."

docker build -t support-triage-env:local -f Dockerfile .
docker run --rm -e OPENAI_API_KEY=$env:OPENAI_API_KEY -e API_BASE_URL=https://api.openai.com/v1 -e MODEL_NAME=gpt-4.1-mini -w /app/env support-triage-env:local python inference.py
