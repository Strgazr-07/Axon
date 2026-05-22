"""
Inter-agent communication message schemas.

All communication routes through the Master Agent — agents never
communicate directly. This module defines the message types and
the message bus that enforces this constraint.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

from axon.protocol.brief import Priority, RiskLevel


class MessageType(str, Enum):
    """Types of messages that flow through the message bus."""
    ASSIGNMENT = "assignment"    # Master → Agent: here is your sub-task
    RESULT = "result"            # Agent → Master: here is my completed output
    STATUS = "status"            # Agent → Master: progress update
    ESCALATION = "escalation"    # Agent → Master: I cannot complete this
    HEARTBEAT = "heartbeat"      # Agent → Master: I'm alive, still working


class AgentMessage(BaseModel):
    """A single message in the inter-agent communication protocol."""
    # Identity
    message_id: str = Field(default_factory=lambda: f"msg-{uuid.uuid4().hex[:8]}")
    task_id: str
    sub_task_id: str = ""
    sender: str                          # "master" or agent_id
    recipient: str                       # "master" or agent_id
    timestamp: datetime = Field(default_factory=datetime.now)

    # Content
    message_type: MessageType
    payload: dict = Field(default_factory=dict)

    # Context
    injected_crystals: list[str] = Field(default_factory=list)
    deadline_tokens: int = 4000
    priority: Priority = Priority.NORMAL

    # Safety
    rollback_snapshot_id: str = ""
    risk_budget: RiskLevel = RiskLevel.READ
