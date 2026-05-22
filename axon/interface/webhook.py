"""Webhook delivery helper."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class WebhookDeliveryResult:
    """Result of one webhook delivery sequence."""

    ok: bool
    status_code: int
    attempts: int
    response_text: str = ""
    error: str = ""


class WebhookDispatcher:
    """POST JSON payloads to callback URLs with retries."""

    def __init__(self, timeout_seconds: float = 6.0, retries: int = 2, backoff_seconds: float = 0.5) -> None:
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.backoff_seconds = backoff_seconds

    async def send_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> WebhookDeliveryResult:
        headers = {"Content-Type": "application/json", **(headers or {})}
        data = json.dumps(payload).encode("utf-8")

        last_status = 0
        last_error = ""
        last_body = ""
        for attempt in range(1, self.retries + 2):
            try:
                result = await asyncio.to_thread(self._send_once, url, data, headers)
                status, body = result
                last_status, last_body = status, body
                if 200 <= status < 300:
                    return WebhookDeliveryResult(
                        ok=True,
                        status_code=status,
                        attempts=attempt,
                        response_text=body,
                    )
                last_error = f"HTTP {status}"
            except Exception as exc:
                last_error = str(exc)

            if attempt <= self.retries:
                await asyncio.sleep(self.backoff_seconds * attempt)

        return WebhookDeliveryResult(
            ok=False,
            status_code=last_status,
            attempts=self.retries + 1,
            response_text=last_body,
            error=last_error,
        )

    def _send_once(
        self,
        url: str,
        data: bytes,
        headers: dict[str, str],
    ) -> tuple[int, str]:
        request = urllib.request.Request(url=url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                status = int(response.status)
                body = response.read().decode("utf-8", errors="replace")
                return status, body
        except urllib.error.HTTPError as http_error:
            body = http_error.read().decode("utf-8", errors="replace")
            return int(http_error.code), body
