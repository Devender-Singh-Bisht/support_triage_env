# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Support Triage Env Environment Implementation.

Dataset-backed support ticket triage environment.
"""

import json
import random
from pathlib import Path
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import GroundTruth, RewardBreakdown, SupportTriageAction, SupportTriageObservation
    from .graders import compute_reward
except ImportError:
    from models import GroundTruth, RewardBreakdown, SupportTriageAction, SupportTriageObservation
    from server.graders import compute_reward


class SupportTriageEnvironment(Environment):
    """
    Ticket triage environment over a synthetic support dataset.
    """

    # Enable concurrent WebSocket sessions.
    # Set to True if your environment isolates state between instances.
    # When True, multiple WebSocket clients can connect simultaneously, each
    # getting their own environment instance (when using factory mode in app.py).
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, task_level: str = "all"):
        """Initialize the support_triage_env environment."""
        self._task_level = task_level
        dataset_path = Path(__file__).resolve().parent.parent / "tickets" / "dataset.json"

        with dataset_path.open("r", encoding="utf-8") as f:
            raw_tickets = json.load(f)

        if task_level not in {"easy", "medium", "hard", "all"}:
            raise ValueError("task_level must be one of: easy, medium, hard, all")

        if task_level == "all":
            filtered = list(raw_tickets)
        else:
            filtered = [item for item in raw_tickets if item.get("difficulty") == task_level]
        if not filtered:
            raise ValueError(f"No tickets found for task_level={task_level}")

        self._tickets: list[SupportTriageObservation] = []
        self._truths: dict[str, GroundTruth] = {}

        for item in filtered:
            observation = SupportTriageObservation(
                ticket_id=item["ticket_id"],
                subject=item["subject"],
                body=item["body"],
                customer_tier=item["customer_tier"],
                previous_tickets=item["previous_tickets"],
                timestamp=item["timestamp"],
                channel=item["channel"],
            )
            truth = GroundTruth(
                ticket_id=item["ticket_id"],
                correct_priority=item["correct_priority"],
                correct_team=item["correct_team"],
                difficulty=item["difficulty"],
                category=item["category"],
            )

            self._tickets.append(observation)
            self._truths[truth.ticket_id] = truth

        self._current_index = 0
        self._state = State(episode_id=str(uuid4()), step_count=0)

    @staticmethod
    def _set_feedback(
        observation: SupportTriageObservation,
        *,
        done: bool,
        reward_value: float,
        reward_breakdown: RewardBreakdown,
        difficulty: str,
    ) -> SupportTriageObservation:
        """Attach reward fields and metadata to an observation instance."""
        metadata = getattr(observation, "metadata", None)
        updated_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        if hasattr(reward_breakdown, "model_dump"):
            reward_data = reward_breakdown.model_dump()
        else:
            reward_data = reward_breakdown.dict()
        updated_metadata["reward_breakdown"] = reward_data
        updated_metadata["difficulty"] = difficulty

        update_payload = {
            "done": done,
            "reward": reward_value,
            "metadata": updated_metadata,
        }

        if hasattr(observation, "model_copy"):
            return observation.model_copy(update=update_payload, deep=True)
        return observation.copy(update=update_payload, deep=True)

    def reset(self) -> SupportTriageObservation:
        """
        Reset the environment.

        Returns:
            First ticket observation for a new randomized episode order
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        random.shuffle(self._tickets)
        self._current_index = 0

        if not self._tickets:
            raise RuntimeError("No tickets loaded for the selected task level")

        initial = self._tickets[0]
        initial_truth = self._truths[initial.ticket_id]
        return self._set_feedback(
            initial,
            done=False,
            reward_value=0.0,
            reward_breakdown=RewardBreakdown(
                priority=0.0,
                routing=0.0,
                response=0.0,
                length=0.0,
                harmful=0.0,
                sla=0.0,
                trap=0.0,
                total=0.0,
            ),
            difficulty=initial_truth.difficulty,
        )

    def step(self, action: SupportTriageAction) -> SupportTriageObservation:  # type: ignore[override]
        """
        Execute one triage step against the current ticket.

        Args:
            action: SupportTriageAction with triage decision and response draft

        Returns:
            Next observation, with reward and metadata from this step attached
        """
        if self._current_index >= len(self._tickets):
            raise RuntimeError("Episode is done. Call reset() before stepping again.")

        current_ticket = self._tickets[self._current_index]
        truth = self._truths[current_ticket.ticket_id]
        reward_task_level = truth.difficulty if self._task_level == "all" else self._task_level
        reward_breakdown = compute_reward(
            action=action,
            truth=truth,
            observation=current_ticket,
            task_level=reward_task_level,
        )

        self._state.step_count += 1
        self._current_index += 1

        done = self._current_index >= len(self._tickets)
        if done:
            target_observation = current_ticket
        else:
            target_observation = self._tickets[self._current_index]

        return self._set_feedback(
            target_observation,
            done=done,
            reward_value=reward_breakdown.total,
            reward_breakdown=reward_breakdown,
            difficulty=truth.difficulty,
        )

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
