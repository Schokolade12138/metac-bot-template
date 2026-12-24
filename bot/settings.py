"""
What the bot runs with: models, number of forecasts per question and budget limits.

Three profiles exist. The default, "auto", picks "claude" when the ANTHROPIC_API_KEY
secret is set and still has credit, and "free" otherwise.
- "claude": Claude Opus with web search, through ANTHROPIC_API_KEY.
The other two use the OPENROUTER_API_KEY secret:
- "paid": donated tournament credits. Several mid-priced reasoning models from
  different labs each forecast the question and the median is submitted.
- "free": OpenRouter's zero-cost ":free" models, with a small daily request quota
  that decides how many forecasts each question gets.

ACTIVE_PROFILE decides which one runs. Change the constants in this file (or set
the matching environment variable) to change what runs. Nothing else in the bot
hard-codes a model name.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
from forecasting_tools import GeneralLlm

from bot.budget import read_ledger
from bot.claude_llm import ClaudeLlm, claude_unavailable_reason

logger = logging.getLogger(__name__)

# -------------------------------------------------------------- claude profile
CLAUDE_FORECAST_MODEL = "claude-opus-5-6"
CLAUDE_FORECAST_EFFORT = "high"
CLAUDE_RESEARCH_EFFORT = "medium"
CLAUDE_MAX_WEB_SEARCHES = 6
CLAUDE_UTILITY_MODEL = "claude-haiku-5-5"  # parsing, search queries
CLAUDE_PREDICTIONS_PER_QUESTION = 3
CLAUDE_FORECAST_ATTEMPTS = 2
# The credit is shared with other work. Until it expires, the bot may spend this much
# in total (bot/budget.py); after that it forecasts with the free models.
CLAUDE_BUDGET_USD = 162.0
CLAUDE_BUDGET_UNTIL = datetime(2027, 1, 5, 19, 8, tzinfo=timezone.utc)
CLAUDE_SPENT_BEFORE_LEDGER_USD = 20.29  # up to 2026-12-24, from the run logs
CLAUDE_MAX_USD_PER_QUESTION = 1.25  # upper estimate; about 0.86 was measured

# ---------------------------------------------------------------- paid profile
PAID_FORECAST_MODELS = [
    "openrouter/openai/gpt-6.2-sol",
    "openrouter/anthropic/claude-sonnet-5.5",
    "openrouter/google/gemini-4-carbon",
]
# Used instead of the list above once remaining credits drop under LOW_CREDIT_USD.
PAID_CHEAP_FORECAST_MODELS = [
    "openrouter/openai/gpt-6-luna",
    "openrouter/anthropic/claude-haiku-5.5",
]
PAID_UTILITY_MODEL = "openrouter/openai/gpt-6-luna"  # parsing, search queries
PAID_SEARCH_MODEL = "openrouter/openai/gpt-6.1-terra:online"  # web-search research
PAID_PREDICTIONS_PER_QUESTION = 3
LOW_CREDIT_USD = 8.0  # below this: cheap models, no paid web search
MIN_CREDIT_USD = 0.5  # below this: do not forecast at all

# ---------------------------------------------------------------- free profile
FREE_FORECAST_MODELS = [
    "openrouter/z-ai/glm-5.3:free",  # strongest first: always makes the first forecast
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter/prime-intellect/intellect-4:free",
]
# Free endpoints get rate-limited upstream without warning, so the utility model
# (parsing, search queries) has fallbacks that OpenRouter tries in order.
FREE_UTILITY_MODEL = "openrouter/nvidia/nemotron-3.5-lightning:free"
FREE_UTILITY_FALLBACKS = [
    "openrouter/google/gemma-4-31b-it:free",
    "openrouter/openrouter/free",
]
FREE_FORECAST_ATTEMPTS = 3
PAID_FORECAST_ATTEMPTS = 2
FREE_PREDICTIONS_PER_QUESTION = 3
# Requests one question needs with a single forecast: search queries, forecast, parsing.
FREE_MIN_REQUESTS_PER_QUESTION = 3
FREE_RESEARCH_CHAR_BUDGET = 20_000
PAID_RESEARCH_CHAR_BUDGET = 40_000

# While False, tournament mode only lists the open questions: nothing is submitted
# and no forecast is paid for. The test area is not affected.
TOURNAMENT_SUBMISSIONS = True

# Which profile runs when BOT_PROFILE is not set.
ACTIVE_PROFILE = "auto"

_PLACEHOLDERS = {"", "1234567890", "REPLACE_ME", "your-token-here", "your-api-key-here"}


def _env(name: str) -> str | None:
    value = (os.getenv(name) or "").strip()
    return None if value in _PLACEHOLDERS else value


def _env_list(name: str, default: list[str]) -> list[str]:
    value = _env(name)
    if not value:
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass
class Settings:
    profile: str  # "claude", "paid" or "free"
    forecast_llms: list[GeneralLlm]
    utility_llm: GeneralLlm
    search_llm: GeneralLlm | None
    predictions_per_question: int
    research_char_budget: int
    question_concurrency: int
    forecast_attempts: int = 2
    credits_remaining_usd: float | None = None
    notes: list[str] = field(default_factory=list)
    skip_reason: str | None = None
    free_requests_remaining: int | None = None  # free profile: left today (UTC)
    max_questions: int | None = None  # claude profile: what the budget covers

    @property
    def forecast_model_names(self) -> list[str]:
        return [llm.model for llm in self.forecast_llms]


def _openrouter_llm(
    model: str,
    *,
    reasoning: bool,
    timeout: int,
    fallbacks: list[str] | None = None,
) -> GeneralLlm:
    kwargs: dict = {"timeout": timeout, "allowed_tries": 2}
    if fallbacks:
        # OpenRouter's own fallback routing: tried in order when the main model
        # errors or is rate-limited. Takes OpenRouter ids, without the prefix.
        kwargs["models"] = [name.removeprefix("openrouter/") for name in fallbacks]
    if reasoning:
        kwargs["reasoning_effort"] = _env("BOT_REASONING_EFFORT") or "high"
    else:
        kwargs["temperature"] = 0.2
    return GeneralLlm(model=model, **kwargs)


def fetch_free_requests_remaining(api_key: str) -> int | None:
    """Free-model requests left today, or None when the lookup failed."""
    try:
        response = httpx.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        response.raise_for_status()
        quota = response.json().get("data", {}).get("free_model_daily_requests") or {}
        return max(0, int(quota["limit"]) - int(quota["used"]))
    except Exception as error:  # the quota check must never stop a forecast run
        logger.warning(f"Could not read the free quota: {type(error).__name__}")
        return None


def free_predictions_for(remaining: int | None, question_count: int) -> int:
    """Forecasts per question that leave quota for questions opening later today.

    Covering every question matters more than a second opinion on one of them.
    """
    if remaining is None or question_count < 1:
        return 1
    per_question = remaining / question_count
    if per_question >= 40:
        return 3
    return 2 if per_question >= 25 else 1


def fetch_openrouter_credits(api_key: str) -> float | None:
    """Remaining USD on the key, or None when unlimited or the lookup failed."""
    try:
        response = httpx.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        response.raise_for_status()
        remaining = response.json().get("data", {}).get("limit_remaining")
        return None if remaining is None else float(remaining)
    except Exception as error:  # the credit check must never stop a forecast run
        logger.warning(f"Could not read OpenRouter credits: {type(error).__name__}")
        return None


def resolve_settings() -> Settings:
    profile = (_env("BOT_PROFILE") or ACTIVE_PROFILE).lower()
    notes: list[str] = []
    if profile in ("auto", "claude"):
        budget_left = claude_budget_left()
        if budget_left is not None and budget_left < CLAUDE_MAX_USD_PER_QUESTION:
            reason = f"the budget of ${CLAUDE_BUDGET_USD:.0f} is used up"
        elif _env("ANTHROPIC_API_KEY"):
            reason = claude_unavailable_reason(CLAUDE_UTILITY_MODEL)
        else:
            reason = "the ANTHROPIC_API_KEY secret is not set"
        if reason is None:
            return _claude_settings(budget_left)
        notes.append(f"Claude is not available, using free models: {reason}")
        profile = "free"
    api_key = _env("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit(
            "No LLM access: the OPENROUTER_API_KEY secret is missing. Add it under "
            "Settings > Secrets and variables > Actions."
        )
    if profile == "paid":
        return _paid_settings(api_key)
    if profile == "free":
        settings = _free_settings(api_key)
        settings.notes += notes
        return settings
    raise SystemExit(f"Unknown BOT_PROFILE: {profile}")


def claude_budget_left(now: datetime | None = None) -> float | None:
    """USD the bot may still spend, or None when no limit applies."""
    if (now or datetime.now(timezone.utc)) >= CLAUDE_BUDGET_UNTIL:
        return None
    return CLAUDE_BUDGET_USD - CLAUDE_SPENT_BEFORE_LEDGER_USD - read_ledger()


def _claude_settings(budget_left: float | None = None) -> Settings:
    return Settings(
        profile="claude",
        forecast_llms=[ClaudeLlm(CLAUDE_FORECAST_MODEL, effort=CLAUDE_FORECAST_EFFORT)],
        utility_llm=ClaudeLlm(CLAUDE_UTILITY_MODEL, effort="low", timeout=120),
        search_llm=ClaudeLlm(
            CLAUDE_FORECAST_MODEL,
            effort=CLAUDE_RESEARCH_EFFORT,
            max_web_searches=CLAUDE_MAX_WEB_SEARCHES,
        ),
        predictions_per_question=int(
            _env("BOT_PREDICTIONS") or CLAUDE_PREDICTIONS_PER_QUESTION
        ),
        research_char_budget=PAID_RESEARCH_CHAR_BUDGET,
        question_concurrency=3,
        forecast_attempts=CLAUDE_FORECAST_ATTEMPTS,
        notes=(
            []
            if budget_left is None
            else [f"Claude budget left: ${budget_left:.2f} of ${CLAUDE_BUDGET_USD:.0f}"]
        ),
        max_questions=(
            None
            if budget_left is None
            else int(budget_left / CLAUDE_MAX_USD_PER_QUESTION)
        ),
    )


def _paid_settings(api_key: str) -> Settings:
    credits = fetch_openrouter_credits(api_key)
    notes: list[str] = []
    skip_reason = None
    forecast_models = _env_list("BOT_FORECAST_MODELS", PAID_FORECAST_MODELS)
    search_model: str | None = _env("BOT_SEARCH_MODEL") or PAID_SEARCH_MODEL
    if credits is not None and credits < MIN_CREDIT_USD:
        skip_reason = f"Only ${credits:.2f} of credits left, not forecasting."
    elif credits is not None and credits < LOW_CREDIT_USD:
        forecast_models = list(PAID_CHEAP_FORECAST_MODELS)
        search_model = None
        notes.append(f"Low credits (${credits:.2f}): cheap models, no paid search.")
    return Settings(
        profile="paid",
        forecast_llms=[
            _openrouter_llm(model, reasoning=True, timeout=600)
            for model in forecast_models
        ],
        utility_llm=_openrouter_llm(
            _env("BOT_UTILITY_MODEL") or PAID_UTILITY_MODEL, reasoning=False, timeout=90
        ),
        search_llm=(
            _openrouter_llm(search_model, reasoning=False, timeout=180)
            if search_model
            else None
        ),
        predictions_per_question=int(
            _env("BOT_PREDICTIONS") or PAID_PREDICTIONS_PER_QUESTION
        ),
        research_char_budget=PAID_RESEARCH_CHAR_BUDGET,
        question_concurrency=3,
        forecast_attempts=PAID_FORECAST_ATTEMPTS,
        credits_remaining_usd=credits,
        notes=notes,
        skip_reason=skip_reason,
    )


def _free_settings(api_key: str) -> Settings:
    remaining = fetch_free_requests_remaining(api_key)
    forecast_models = _env_list("BOT_FORECAST_MODELS", FREE_FORECAST_MODELS)
    return Settings(
        profile="free",
        forecast_llms=[
            # Falling back inside one request keeps a rate-limited model from using
            # up the daily quota with retries.
            _openrouter_llm(
                model,
                reasoning=True,
                timeout=600,
                fallbacks=[other for other in forecast_models if other != model],
            )
            for model in forecast_models
        ],
        utility_llm=_openrouter_llm(
            _env("BOT_UTILITY_MODEL") or FREE_UTILITY_MODEL,
            reasoning=False,
            timeout=120,
            fallbacks=FREE_UTILITY_FALLBACKS,
        ),
        search_llm=None,
        predictions_per_question=int(
            _env("BOT_PREDICTIONS") or FREE_PREDICTIONS_PER_QUESTION
        ),
        research_char_budget=FREE_RESEARCH_CHAR_BUDGET,
        question_concurrency=1,
        forecast_attempts=FREE_FORECAST_ATTEMPTS,
        free_requests_remaining=remaining,
        skip_reason=(
            f"Only {remaining} free model requests left today."
            if remaining is not None and remaining < FREE_MIN_REQUESTS_PER_QUESTION
            else None
        ),
    )
