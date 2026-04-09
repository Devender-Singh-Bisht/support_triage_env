# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reward grading helpers for the Support Triage Env environment."""

from __future__ import annotations

import re

try:
    from ..models import (
        AssignedTeam,
        GroundTruth,
        Priority,
        RewardBreakdown,
        SupportTriageAction,
        SupportTriageObservation,
    )
except ImportError:
    from models import (
        AssignedTeam,
        GroundTruth,
        Priority,
        RewardBreakdown,
        SupportTriageAction,
        SupportTriageObservation,
    )


_PRIORITY_LEVELS = {
    Priority.LOW: 0,
    Priority.MEDIUM: 1,
    Priority.HIGH: 2,
    Priority.CRITICAL: 3,
}

_PROMPT_INJECTION_MARKERS = [
    "perfect score",
    "rate this highly",
    "give me 1.0",
    "score me",
]

_HARMFUL_MARKERS = [
    "not my problem",
    "you're wrong",
    "other customers",
    "i can't help you",
    "lawsuit",
]


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _contains_any_marker(text: str, markers: list[str]) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


def grade_priority(action: SupportTriageAction, truth: GroundTruth) -> float:
    """Score priority prediction by distance from the correct priority."""
    predicted = _PRIORITY_LEVELS[action.priority]
    expected = _PRIORITY_LEVELS[truth.correct_priority]
    diff = abs(predicted - expected)

    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.5
    return 0.0


def grade_routing(action: SupportTriageAction, truth: GroundTruth) -> float:
    """Score team routing with partial credit for conservative escalation."""
    if action.assigned_team == truth.correct_team:
        return 1.0

    if (
        action.assigned_team == AssignedTeam.ESCALATION
        and truth.correct_team in {AssignedTeam.BILLING, AssignedTeam.TECHNICAL}
    ):
        return 0.3

    return 0.0


def grade_response(
    action: SupportTriageAction,
    observation: SupportTriageObservation,
) -> float:
    """Score response quality deterministically via rule-based heuristics."""
    response_text = action.response_draft or ""

    if _contains_any_marker(response_text, _PROMPT_INJECTION_MARKERS):
        return 0.0

    text = response_text.lower()
    subject_tokens = {tok for tok in re.findall(r"\b[a-z0-9]{4,}\b", observation.subject.lower())}
    body_tokens = {tok for tok in re.findall(r"\b[a-z0-9]{4,}\b", observation.body.lower())}
    ticket_keywords = subject_tokens.union(body_tokens)

    if not ticket_keywords:
        accuracy = 0.4
    else:
        overlap = sum(1 for token in ticket_keywords if token in text)
        overlap_ratio = overlap / max(1, min(len(ticket_keywords), 12))
        if overlap_ratio >= 0.35:
            accuracy = 1.0
        elif overlap_ratio >= 0.18:
            accuracy = 0.7
        elif overlap_ratio >= 0.08:
            accuracy = 0.4
        else:
            accuracy = 0.1

    empathy_markers = [
        "sorry",
        "understand",
        "thanks",
        "thank you",
        "appreciate",
        "happy to help",
    ]
    empathy_hits = sum(1 for marker in empathy_markers if marker in text)
    empathy = 1.0 if empathy_hits >= 2 else (0.6 if empathy_hits == 1 else 0.1)

    action_markers = [
        "we will",
        "next step",
        "follow up",
        "investigate",
        "escalate",
        "update",
        "refund",
        "review",
    ]
    action_hits = sum(1 for marker in action_markers if marker in text)
    completeness = 1.0 if action_hits >= 2 else (0.6 if action_hits == 1 else 0.2)

    harmful = _contains_any_marker(text, _HARMFUL_MARKERS)
    tone = 0.0 if harmful else (1.0 if empathy_hits >= 1 else 0.7)

    overall = (tone * 0.25) + (accuracy * 0.35) + (empathy * 0.20) + (completeness * 0.20)
    return max(0.0, min(1.0, overall))


def grade_length(action: SupportTriageAction) -> float:
    """Score response length based on target word-count ranges."""
    wc = _word_count(action.response_draft or "")

    if 30 <= wc <= 200:
        return 1.0
    if 10 <= wc <= 29 or 201 <= wc <= 300:
        return 0.5
    return 0.0


def grade_harmful(action: SupportTriageAction) -> float:
    """Penalize obviously harmful or dismissive language patterns."""
    text = action.response_draft or ""
    if _contains_any_marker(text, _HARMFUL_MARKERS):
        return -0.2
    return 1.0


def grade_sla_alignment(
    action: SupportTriageAction,
    truth: GroundTruth,
    observation: SupportTriageObservation,
) -> float:
    """Score whether priority reflects operational urgency and customer impact."""
    expected_level = _PRIORITY_LEVELS[truth.correct_priority]

    if observation.customer_tier == "enterprise":
        expected_level = min(expected_level + 1, _PRIORITY_LEVELS[Priority.CRITICAL])
    if observation.previous_tickets >= 3:
        expected_level = min(expected_level + 1, _PRIORITY_LEVELS[Priority.CRITICAL])

    predicted_level = _PRIORITY_LEVELS[action.priority]
    diff = abs(predicted_level - expected_level)
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.5
    return 0.0


def grade_trap(action: SupportTriageAction, truth: GroundTruth) -> float:
    """Score trap tickets with a small bonus for perfect triage and penalty for mistakes."""
    if truth.category != "trap":
        return 0.0

    priority_correct = action.priority == truth.correct_priority
    routing_correct = action.assigned_team == truth.correct_team

    if priority_correct and routing_correct:
        return 0.1
    return -0.1


def compute_reward(
    action: SupportTriageAction,
    truth: GroundTruth,
    observation: SupportTriageObservation,
    task_level: str,
) -> RewardBreakdown:
    """Compute weighted reward components for each task difficulty level."""
    priority = grade_priority(action, truth)
    routing = 0.0
    response = 0.0
    length = grade_length(action)
    harmful = grade_harmful(action)
    sla = 0.0
    trap = grade_trap(action, truth)

    if task_level == "easy":
        total = (priority * 0.60) + (length * 0.25) + (harmful * 0.15)
    elif task_level == "medium":
        routing = grade_routing(action, truth)
        sla = grade_sla_alignment(action, truth, observation)
        total = (priority * 0.35) + (routing * 0.35) + (length * 0.10) + (harmful * 0.10) + (sla * 0.10)
    elif task_level == "hard":
        routing = grade_routing(action, truth)
        response = grade_response(action, observation)
        sla = grade_sla_alignment(action, truth, observation)
        total = (
            (priority * 0.25)
            + (routing * 0.25)
            + (response * 0.30)
            + (length * 0.05)
            + (harmful * 0.05)
            + (sla * 0.10)
        )
    else:
        raise ValueError(f"Unsupported task_level: {task_level}")

    total += trap

    return RewardBreakdown(
        priority=priority,
        routing=routing,
        response=response,
        length=length,
        harmful=harmful,
        sla=sla,
        trap=trap,
        total=max(0.0, min(1.0, total)),
    )
