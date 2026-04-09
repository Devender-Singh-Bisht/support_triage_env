# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Support Triage Env Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

try:
    from .models import SupportTriageAction, SupportTriageObservation
except ImportError:
    from models import SupportTriageAction, SupportTriageObservation


class SupportTriageEnv(
    EnvClient[SupportTriageAction, SupportTriageObservation, State]
):
    """
    Client for the Support Triage Env Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with SupportTriageEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.ticket_id, result.observation.subject)
        ...
        ...     result = client.step(SupportTriageAction(
        ...         priority="high",
        ...         assigned_team="technical",
        ...         response_draft="Thanks for reporting this. We are investigating now and will follow up shortly.",
        ...         internal_note="Customer blocked by app crash; prioritize troubleshooting.",
        ...     ))
        ...     print(result.reward, result.done)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = SupportTriageEnv.from_docker_image("support_triage_env-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(SupportTriageAction(
        ...         priority="medium",
        ...         assigned_team="billing",
        ...         response_draft="Thank you for contacting us. We will review your billing issue and update you soon.",
        ...         internal_note="Verify duplicate charge and issue correction if confirmed.",
        ...     ))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: SupportTriageAction) -> Dict:
        """
        Convert SupportTriageAction to JSON payload for step message.

        Args:
            action: SupportTriageAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "priority": action.priority.value,
            "assigned_team": action.assigned_team.value,
            "response_draft": action.response_draft,
            "internal_note": action.internal_note,
        }

    def _parse_result(self, payload: Dict) -> StepResult[SupportTriageObservation]:
        """
        Parse server response into StepResult[SupportTriageObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with SupportTriageObservation
        """
        obs_data = payload.get("observation", {})
        observation = SupportTriageObservation(
            ticket_id=obs_data.get("ticket_id", ""),
            subject=obs_data.get("subject", ""),
            body=obs_data.get("body", ""),
            customer_tier=obs_data.get("customer_tier", "free"),
            previous_tickets=obs_data.get("previous_tickets", 0),
            timestamp=obs_data.get("timestamp"),
            channel=obs_data.get("channel", "email"),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
