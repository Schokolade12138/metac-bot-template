"""Claude through the official Anthropic SDK, in the shape the framework expects."""

from __future__ import annotations

import logging
from typing import Any

import anthropic
from forecasting_tools import GeneralLlm
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

logger = logging.getLogger(__name__)

# USD per million tokens (input, output), for the cost line of the run summary.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-haiku-5-5": (0.1, 0.5),
}
WEB_SEARCH_USD = 0.01
MAX_OUTPUT_TOKENS = 32_000
MAX_CONTINUATIONS = 5

# Estimated USD used in this run, by model.
SPENT: dict[str, float] = {}


def estimate_cost(model: str, usage: Any) -> float:
    price_in, price_out = PRICES[model]
    server_tools = getattr(usage, "server_tool_use", None)
    searches = getattr(server_tools, "web_search_requests", 0) or 0
    return (
        usage.input_tokens * price_in
        + (usage.cache_creation_input_tokens or 0) * price_in * 1.25
        + (usage.cache_read_input_tokens or 0) * price_in * 0.1
        + usage.output_tokens * price_out
    ) / 1e6 + searches * WEB_SEARCH_USD


class ClaudeLlm(GeneralLlm):
    def __init__(
        self,
        model: str,
        *,
        effort: str,
        max_web_searches: int = 0,
        timeout: int = 600,
        allowed_tries: int = 2,
    ) -> None:
        super().__init__(
            model=f"anthropic/{model}", timeout=timeout, allowed_tries=allowed_tries
        )
        self.claude_model = model
        self.effort = effort
        self.request_timeout = timeout
        self.tools: list[dict[str, Any]] = (
            [
                {
                    "type": "web_search_20260318",
                    "name": "web_search",
                    "max_uses": max_web_searches,
                }
            ]
            if max_web_searches
            else []
        )

    async def _mockable_direct_call_to_model(self, prompt: Any) -> TextTokenCostResponse:
        if not isinstance(prompt, str):
            raise TypeError("ClaudeLlm takes plain text prompts only")
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        cost, tokens_in, tokens_out = 0.0, 0, 0
        texts: list[str] = []
        async with anthropic.AsyncAnthropic(timeout=self.request_timeout) as client:
            for _ in range(MAX_CONTINUATIONS):
                request: dict[str, Any] = {
                    "model": self.claude_model,
                    "max_tokens": MAX_OUTPUT_TOKENS,
                    "output_config": {"effort": self.effort},
                    "messages": messages,
                }
                if self.tools:
                    request["tools"] = self.tools
                async with client.messages.stream(**request) as stream:
                    response = await stream.get_final_message()
                step_cost = estimate_cost(self.claude_model, response.usage)
                SPENT[self.claude_model] = SPENT.get(self.claude_model, 0.0) + step_cost
                cost += step_cost
                tokens_in += response.usage.input_tokens
                tokens_out += response.usage.output_tokens
                texts += [block.text for block in response.content if block.type == "text"]
                if response.stop_reason != "pause_turn":
                    break
                # A long web search turn pauses; sending it back lets it continue.
                messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"Claude stopped early: {response.stop_reason}")
        answer = "".join(texts).strip()
        if not answer:
            raise RuntimeError("Claude returned no text")
        return TextTokenCostResponse(
            data=answer,
            prompt_tokens_used=tokens_in,
            completion_tokens_used=tokens_out,
            total_tokens_used=tokens_in + tokens_out,
            model=self.model,
            cost=cost,
        )


def claude_unavailable_reason(model: str) -> str | None:
    """None when the key works and has credit; otherwise why it can't be used now."""
    try:
        with anthropic.Anthropic(timeout=60) as client:
            client.messages.create(
                model=model,
                max_tokens=64,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": "Reply with OK."}],
            )
        return None
    except anthropic.APIStatusError as error:
        return f"{type(error).__name__} {error.status_code}: {str(error.message)[:200]}"
    except anthropic.APIConnectionError as error:
        return type(error).__name__
