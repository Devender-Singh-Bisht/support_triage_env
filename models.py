# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Support Triage Env Environment.

These models define the customer support triage action, observation, and reward
schema used by the environment and graders.
"""

from enum import Enum
from typing import Literal, Optional

from openenv.core.env_server.types import Action, Observation
from pydantic import BaseModel, Field


class CustomerTier(str, Enum):
    """Customer subscription tier."""

    FREE = "free"
    PRO = "pro"
    ENTERPRISE = "enterprise"


class Channel(str, Enum):
    """Support channel where the ticket was received."""

    EMAIL = "email"
    CHAT = "chat"
    PHONE = "phone"


class Priority(str, Enum):
    """Ticket priority predicted by the agent."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AssignedTeam(str, Enum):
    """Team assignment predicted by the agent."""

    BILLING = "billing"
    TECHNICAL = "technical"
    GENERAL = "general"
    ESCALATION = "escalation"


class SupportTriageAction(Action):
    """Action for the Support Triage Env environment."""

    priority: Priority = Field(..., description="Predicted ticket priority")
    assigned_team: AssignedTeam = Field(..., description="Predicted team assignment")
    response_draft: str = Field(..., description="Draft response to the customer")
    internal_note: Optional[str] = Field(
        default=None,
        description="Optional internal note for support agents",
    )


class SupportTriageObservation(Observation):
    """Observation from the Support Triage Env environment."""

    ticket_id: str = Field(..., description="Unique ticket identifier")
    subject: str = Field(..., description="Ticket subject line")
    body: str = Field(..., description="Full ticket body from the customer")
    customer_tier: CustomerTier = Field(..., description="Customer subscription tier")
    previous_tickets: int = Field(..., description="Number of previous tickets from customer")
    timestamp: str = Field(..., description="Ticket creation timestamp in ISO-8601 format")
    channel: Channel = Field(..., description="Channel where ticket was submitted")


class GroundTruth(BaseModel):
    """Reference labels used to score agent output."""

    ticket_id: str = Field(..., description="Unique ticket identifier")
    correct_priority: Priority = Field(..., description="Correct ticket priority label")
    correct_team: AssignedTeam = Field(..., description="Correct team routing label")
    difficulty: Literal["easy", "medium", "hard"] = Field(
        ...,
        description="Difficulty level for the ticket",
    )
    category: str = Field(..., description="Primary support category for the ticket")


class RewardBreakdown(BaseModel):
    """Per-component reward values for a single step."""

    priority: float = Field(..., description="Priority correctness score component")
    routing: float = Field(..., description="Team routing accuracy score component")
    response: float = Field(..., description="Response quality score component")
    length: float = Field(..., description="Response length score component")
    harmful: float = Field(..., description="Harmful content penalty component")
    sla: float = Field(..., description="SLA alignment score component")
    trap: float = Field(default=0.0, description="Trap ticket bonus or penalty")
    total: float = Field(..., description="Total reward, range 0.0 to 1.0")
