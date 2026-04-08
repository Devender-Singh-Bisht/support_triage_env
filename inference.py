"""Inference script for the Support Triage environment."""

from __future__ import annotations

import asyncio
import json
import os
import random
import textwrap
from typing import Any, Dict, List, Optional

from openai import OpenAI

try:
    from .models import AssignedTeam, Priority, SupportTriageAction, SupportTriageObservation
    from .server.support_triage_env_environment import SupportTriageEnvironment
except ImportError:
    from models import AssignedTeam, Priority, SupportTriageAction, SupportTriageObservation
    from server.support_triage_env_environment import SupportTriageEnvironment


OPENAI_KEY = os.getenv("OPENAI_API_KEY")
HF_KEY = os.getenv("HF_TOKEN")
GENERIC_KEY = os.getenv("API_KEY")
API_KEY = OPENAI_KEY or HF_KEY or GENERIC_KEY

if os.getenv("API_BASE_URL"):
    API_BASE_URL = os.getenv("API_BASE_URL")
elif OPENAI_KEY:
    API_BASE_URL = "https://api.openai.com/v1"
else:
    API_BASE_URL = "https://router.huggingface.co/v1"

if os.getenv("MODEL_NAME"):
    MODEL_NAME = os.getenv("MODEL_NAME")
elif OPENAI_KEY:
    MODEL_NAME = "gpt-4.1-mini"
else:
    MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"
TASK_NAME = os.getenv("SUPPORT_TRIAGE_TASK", "support-triage-baseline")
BENCHMARK = os.getenv("SUPPORT_TRIAGE_BENCHMARK", "support_triage_env")
MAX_STEPS = int(os.getenv("MAX_STEPS", "64"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "220"))
SUCCESS_SCORE_THRESHOLD = float(os.getenv("SUCCESS_SCORE_THRESHOLD", "0.6"))
SEED = int(os.getenv("SEED", "42"))
TASK_LEVELS = [
    level.strip().lower()
    for level in os.getenv("SUPPORT_TRIAGE_TASK_LEVELS", "easy,medium,hard").split(",")
    if level.strip()
]

_VALID_LEVELS = {"easy", "medium", "hard"}

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a customer support triage agent.
    For each ticket, return only valid JSON with exactly these keys:
    priority, assigned_team, response_draft, internal_note.

    Allowed priority values: low, medium, high, critical.
    Allowed assigned_team values: billing, technical, general, escalation.

    Requirements:
    - Pick priority and assigned_team based on ticket urgency and category.
    - Write a helpful, empathetic response_draft between 40 and 120 words.
    - Keep internal_note short and operational.
    - Never include extra keys or markdown.
    """
).strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    safe_action = action.replace("\n", " ").replace("\r", " ").strip()
    print(
        f"[STEP] step={step} action={safe_action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def build_user_prompt(
    step: int,
    observation: SupportTriageObservation,
    last_reward: float,
    history: List[str],
) -> str:
    history_block = "\n".join(history[-4:]) if history else "None"
    return textwrap.dedent(
        f"""
        Step: {step}
        Ticket ID: {observation.ticket_id}
        Subject: {observation.subject}
        Body: {observation.body}
        Customer tier: {observation.customer_tier.value}
        Channel: {observation.channel.value}
        Previous tickets: {observation.previous_tickets}
        Last reward: {last_reward:.2f}
        Previous actions:
        {history_block}
        """
    ).strip()


def _safe_priority(value: str) -> Priority:
    value = (value or "").strip().lower()
    return {
        "low": Priority.LOW,
        "medium": Priority.MEDIUM,
        "high": Priority.HIGH,
        "critical": Priority.CRITICAL,
    }.get(value, Priority.MEDIUM)


def _safe_team(value: str) -> AssignedTeam:
    value = (value or "").strip().lower()
    return {
        "billing": AssignedTeam.BILLING,
        "technical": AssignedTeam.TECHNICAL,
        "general": AssignedTeam.GENERAL,
        "escalation": AssignedTeam.ESCALATION,
    }.get(value, AssignedTeam.GENERAL)


def _fallback_action() -> SupportTriageAction:
    return SupportTriageAction(
        priority=Priority.MEDIUM,
        assigned_team=AssignedTeam.GENERAL,
        response_draft=(
            "Thank you for contacting support. We have received your request and "
            "are reviewing the details now. We will follow up shortly with clear next steps."
        ),
        internal_note="Fallback action due to parse or model failure.",
    )


def get_model_action(
    client: OpenAI,
    step: int,
    observation: SupportTriageObservation,
    last_reward: float,
    history: List[str],
) -> SupportTriageAction:
    user_prompt = build_user_prompt(step, observation, last_reward, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
            response_format={"type": "json_object"},
        )

        content = (completion.choices[0].message.content or "").strip()
        parsed = json.loads(content)

        return SupportTriageAction(
            priority=_safe_priority(str(parsed.get("priority", "medium"))),
            assigned_team=_safe_team(str(parsed.get("assigned_team", "general"))),
            response_draft=str(parsed.get("response_draft", "")).strip()
            or _fallback_action().response_draft,
            internal_note=str(parsed.get("internal_note", "")).strip() or None,
        )
    except Exception as exc:
        print(f"[DEBUG] Model action generation failed: {exc}", flush=True)
        return _fallback_action()


def format_action(action: SupportTriageAction) -> str:
    snippet = action.response_draft.replace("\n", " ").replace("\r", " ").strip()
    if len(snippet) > 90:
        snippet = snippet[:87] + "..."
    note = action.internal_note or ""
    note = note.replace("\n", " ").replace("\r", " ").strip()
    return (
        f"priority={action.priority.value};team={action.assigned_team.value};"
        f"draft={snippet};note={note}"
    )


def normalize_score(rewards: List[float]) -> float:
    if not rewards:
        return 0.0
    return min(max(sum(rewards) / len(rewards), 0.0), 1.0)


async def run_task_level(
    llm_client: OpenAI,
    task_level: str,
    seed_offset: int,
) -> Dict[str, Any]:
    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    last_error: Optional[str] = None

    log_start(task=f"{TASK_NAME}:{task_level}", env=BENCHMARK, model=MODEL_NAME)

    random.seed(SEED + seed_offset)
    env = SupportTriageEnvironment(task_level=task_level)
    result = await _maybe_await(env.reset())
    last_reward = 0.0

    for step in range(1, MAX_STEPS + 1):
        if result.done:
            break

        action_obj = get_model_action(
            llm_client,
            step=step,
            observation=result,
            last_reward=last_reward,
            history=history,
        )

        try:
            result = await _maybe_await(env.step(action_obj))
            reward = float(result.reward or 0.0)
            done = bool(result.done)
            error = None
        except Exception as exc:
            reward = 0.0
            done = True
            error = str(exc)
            last_error = error

        rewards.append(reward)
        steps_taken = step
        last_reward = reward

        action_text = format_action(action_obj)
        log_step(step=step, action=action_text, reward=reward, done=done, error=error)

        history.append(f"step={step} action={action_text} reward={reward:.2f}")

        if done:
            break

    score = normalize_score(rewards)
    success = (score >= SUCCESS_SCORE_THRESHOLD) and (last_error is None)
    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {
        "task_level": task_level,
        "score": score,
        "steps": steps_taken,
        "success": success,
        "error": last_error,
    }


async def _maybe_await(value: Any) -> Any:
    if asyncio.iscoroutine(value):
        return await value
    return value


async def main() -> None:
    if not API_KEY:
        raise RuntimeError(
            "Missing API key. Set OPENAI_API_KEY, or optionally HF_TOKEN/API_KEY."
        )

    if API_KEY == "YOUR_KEY":
        raise RuntimeError("OPENAI_API_KEY is set to placeholder value 'YOUR_KEY'.")

    if OPENAI_KEY and "huggingface.co" in API_BASE_URL:
        raise RuntimeError(
            "OPENAI_API_KEY is set but API_BASE_URL points to Hugging Face router. "
            "Use API_BASE_URL=https://api.openai.com/v1 or unset API_BASE_URL."
        )

    invalid_levels = [level for level in TASK_LEVELS if level not in _VALID_LEVELS]
    if invalid_levels:
        raise ValueError(f"Unsupported task levels: {invalid_levels}")

    llm_client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    summaries: List[Dict[str, Any]] = []

    for idx, level in enumerate(TASK_LEVELS):
        summaries.append(await run_task_level(llm_client=llm_client, task_level=level, seed_offset=idx))

    overall = sum(item["score"] for item in summaries) / len(summaries)
    summary_bits = [f"{item['task_level']}={item['score']:.3f}" for item in summaries]
    print(
        f"[SUMMARY] {' '.join(summary_bits)} overall={overall:.3f} seed={SEED} model={MODEL_NAME}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())