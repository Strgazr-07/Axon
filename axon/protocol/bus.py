"""
Async message bus for inter-agent communication.

All message routing passes through this bus. The Master Agent is
the only entity that can dispatch ASSIGNMENT messages. Every message
is logged to the audit trail.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import AsyncIterator

from axon.protocol.messages import AgentMessage, MessageType

logger = logging.getLogger(__name__)


class AgentMessageBus:
    """
    Internal async message bus.
    All inter-agent communication passes through here.
    The Master is the only entity that can dispatch ASSIGNMENT messages.
    """

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[AgentMessage]] = defaultdict(asyncio.Queue)
        self._message_log: list[AgentMessage] = []

    async def publish(self, message: AgentMessage) -> None:
        """Publish a message to the recipient's queue."""
        # Validate: only master can send assignments
        if message.message_type == MessageType.ASSIGNMENT:
            if message.sender != "master":
                raise PermissionError(
                    f"Only master can send ASSIGNMENT messages. "
                    f"Sender '{message.sender}' attempted to send assignment."
                )

        # Route to recipient's queue
        await self._queues[message.recipient].put(message)

        # Log every message
        self._message_log.append(message)
        logger.debug(
            f"Message {message.message_id}: {message.sender} → {message.recipient} "
            f"[{message.message_type.value}]"
        )

    async def subscribe(self, agent_id: str) -> AsyncIterator[AgentMessage]:
        """Subscribe to messages for a specific agent."""
        while True:
            message = await self._queues[agent_id].get()
            yield message

    async def get_next(self, agent_id: str, timeout: float = 30.0) -> AgentMessage | None:
        """Get next message for an agent with timeout."""
        try:
            return await asyncio.wait_for(
                self._queues[agent_id].get(),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            return None

    def get_message_count(self) -> int:
        """Total messages processed."""
        return len(self._message_log)

    def get_messages_for_task(self, task_id: str) -> list[AgentMessage]:
        """Get all messages for a specific task."""
        return [m for m in self._message_log if m.task_id == task_id]
