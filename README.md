---
title: Support Triage Env
emoji: 🎫
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 8000
tags:
  - openenv
---

# Support Triage Env

Support Triage Env is a real-world OpenEnv environment for customer support operations. The agent must triage incoming tickets by predicting urgency, routing to the correct team, and drafting safe, useful customer responses.

## Motivation

Support triage is a practical workflow used by SaaS teams every day. This environment is designed to evaluate whether an agent can:

- prioritize issues by business risk and urgency,
- route requests to billing, technical, general, or escalation teams,
- communicate with clear and empathetic customer-facing language.

## OpenEnv Interface

The environment implements the standard OpenEnv API via typed Pydantic models:

- reset() -> initial observation
- step(action) -> observation, reward, done, info
- state() -> current episode state

Manifest file: openenv.yaml

## Action Space

SupportTriageAction fields:

- priority: low | medium | high | critical
- assigned_team: billing | technical | general | escalation
- response_draft: customer-facing response text
- internal_note: optional operations note

## Observation Space

SupportTriageObservation fields:

- ticket_id: unique ticket identifier
- subject: ticket subject
- body: ticket content
- customer_tier: free | pro | enterprise
- previous_tickets: historical ticket count for customer
- timestamp: ticket timestamp
- channel: email | chat | phone

OpenEnv base fields such as done, reward, and metadata are included by the observation base type.

## Tasks and Difficulty

The dataset includes three difficulty levels, each with deterministic labels:

- easy: straightforward billing and technical triage patterns
- medium: more ambiguous routing and mixed intent tickets
- hard: high-severity and trap-style cases that stress escalation and response quality

Ground-truth labels include:

- correct_priority
- correct_team
- difficulty
- category

## Reward Design

Reward is decomposed into multiple components to provide partial progress signal:

- priority correctness
- routing correctness
- response quality
- response length quality
- harmful language penalty
- trap-ticket bonus or penalty

Difficulty-specific weighting is implemented in server/graders.py. Final reward is clamped to the range [0.0, 1.0].

## Project Structure

support_triage_env/
- client.py: Python client wrapper
- models.py: typed action, observation, and grader models
- inference.py: baseline inference runner with structured logs
- openenv.yaml: OpenEnv manifest
- tickets/dataset.json: triage tickets and labels
- server/app.py: FastAPI app
- server/support_triage_env_environment.py: core environment logic
- server/graders.py: reward and grading functions
- Dockerfile: container build

## Local Setup

1) Install dependencies

Use your preferred environment manager. This project is configured with pyproject.toml and openenv-core.

2) Run server locally

uvicorn server.app:app --host 0.0.0.0 --port 8000

3) Health and docs endpoints

- GET /health
- GET /docs
- GET /schema

## Docker

Build:

docker build -t support-triage-env:local -f Dockerfile .

Run:

docker run --rm -p 8000:8000 support-triage-env:local

## Inference Baseline

The required baseline script is at repository root:

- inference.py

It uses OpenAI client calls and emits structured logs in [START], [STEP], [END], and [SUMMARY] format.
The script evaluates easy, medium, and hard tasks in one run (configurable via SUPPORT_TRIAGE_TASK_LEVELS).

Required environment variables for hackathon evaluation:

- OPENAI_API_KEY
- API_BASE_URL
- MODEL_NAME
- SEED (default: 42)

Optional compatibility variables:

- HF_TOKEN
- API_KEY

Example run:

python inference.py

PowerShell helper (Windows):

./scripts/run_openai_baseline.ps1

## Baseline Scores

Deterministic keyword baseline with fixed seed over the local dataset:

- easy: 0.485
- medium: 0.450
- hard: 0.390
- overall: 0.442

Quota-limited OpenAI run (inference.py) from latest local run:

- model: gpt-4.1-mini
- easy: 0.725
- medium: 0.550
- hard: 0.312
- overall: 0.529

Note: this OpenAI run hit `insufficient_quota (429)` on all model calls, so actions fell back to the deterministic fallback policy and the scores are fallback-only.

## Validation Checklist

Before submission:

- python -m openenv.cli validate passes
- Docker image builds and server starts
- reset/step/state endpoints respond
- inference.py runs successfully with required env vars
- dataset and graders cover easy, medium, and hard tasks

Validation helper (Windows):

./scripts/validate.ps1

## Notes

- This README reflects the current support triage implementation (not an echo environment).
- For Hugging Face Space deployments, ensure the Space is tagged with openenv and points to this Dockerized app.
