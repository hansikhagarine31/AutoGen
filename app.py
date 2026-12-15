"""AutoGen multi-agent projects backend.

Five AutoGen projects (3, 4, 5, 7 and 9) exposed as POST /autogen/agentN, an interactive
dashboard at GET / and a health check at GET /health. Model: Google Gemini via its
OpenAI-compatible endpoint (GEMINI_MODEL, default gemini-3.1-flash-lite).
"""
import ast
import asyncio
import json
import os
import re
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core.code_executor import CodeResult
from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

# ---------- env loading (a local .env file, if present; real environment variables win) ----------
_ENV_FILE = Path(__file__).parent / ".env"
if _ENV_FILE.exists():
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
RUN_TIMEOUT_SECONDS = 90
QUEUE_WAIT_SECONDS = 100  # how long a request may wait for its turn before we say "busy"
MODEL_CALL_TIMEOUT_SECONDS = 40
MAX_INPUT_CHARS = 60_000
DEFAULT_MODEL = "gemini-3.1-flash-lite"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
MIN_CALL_GAP_SECONDS = 4.0  # minimum spacing between Gemini calls (free-tier requests per minute)
RATE_LIMIT_RETRIES = 3  # retries after an HTTP 429, with exponential backoff
RATE_LIMIT_BACKOFF_SECONDS = 5.0  # first wait; doubles on each retry
RATE_LIMIT_MAX_WAIT_SECONDS = 30.0

# Take the API key out of the process environment. Code that the agents execute runs in a
# child process that inherits os.environ, so a key left there could be printed back to a caller.
GEMINI_API_KEY = os.environ.pop("GEMINI_API_KEY", None)

# One run at a time keeps us inside the free Gemini quota. (Run uvicorn with a single worker:
# the lock is per process.)
_run_lock = asyncio.Semaphore(1)


class ConfigError(RuntimeError):
    """The server itself is not set up (missing API key)."""


def redact(text: str) -> str:
    """Remove the API key from any text before it is logged."""
    return text.replace(GEMINI_API_KEY, "[redacted]") if GEMINI_API_KEY else text


def log_error(where: str, exc: Exception) -> None:
    print(f"[{where}] {type(exc).__name__}: {redact(str(exc))[:300]}")


_call_gap_lock = asyncio.Lock()
_last_call_at = 0.0


async def _wait_for_call_slot() -> None:
    """Keep at least MIN_CALL_GAP_SECONDS between the starts of consecutive model calls."""
    global _last_call_at
    async with _call_gap_lock:
        wait = _last_call_at + MIN_CALL_GAP_SECONDS - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        _last_call_at = time.monotonic()


def _is_rate_limited(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or type(exc).__name__ == "RateLimitError"


def _is_retryable(exc: Exception) -> bool:
    """HTTP 429 (rate limit) or 503 (model temporarily overloaded)."""
    return _is_rate_limited(exc) or getattr(exc, "status_code", None) == 503


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


# Gemini 3 models reject a request whose tool-call history lacks the thought signature returned
# with each function call. AutoGen does not carry that field, so it is recorded from responses
# and attached again to the matching tool calls in later requests.
_SIGNATURE_FALLBACK = "skip_thought_signature_validator"


def _keep_thought_signatures(client) -> None:
    completions = client._client.chat.completions
    real_sdk_create = completions.create
    signatures: dict[str, str] = {}

    async def create_with_signatures(*args, **kwargs):
        for msg in kwargs.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                for call in msg.get("tool_calls") or []:
                    if isinstance(call, dict) and "extra_content" not in call:
                        sig = signatures.get(call.get("id"), _SIGNATURE_FALLBACK)
                        call["extra_content"] = {"google": {"thought_signature": sig}}
        response = await real_sdk_create(*args, **kwargs)
        for choice in getattr(response, "choices", None) or []:
            for call in getattr(choice.message, "tool_calls", None) or []:
                extra = (getattr(call, "model_extra", None) or {}).get("extra_content") or {}
                sig = (extra.get("google") or {}).get("thought_signature")
                if sig and call.id:
                    signatures[call.id] = sig
        return response

    completions.create = create_with_signatures


def make_model_client():
    """Build the Gemini client (OpenAI-compatible endpoint)."""
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    if not GEMINI_API_KEY:
        raise ConfigError("GEMINI_API_KEY must be set.")
    client = OpenAIChatCompletionClient(
        model=GEMINI_MODEL,
        api_key=GEMINI_API_KEY,
        base_url=GEMINI_BASE_URL,
        timeout=MODEL_CALL_TIMEOUT_SECONDS,
        max_retries=0,  # retries are handled below, only for HTTP 429 and 503, with backoff
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
            "multiple_system_messages": True,  # ListMemory adds a second system message
        },
    )
    _keep_thought_signatures(client)
    real_create = client.create

    async def create_with_backoff(*args, **kwargs):
        # Every call waits for its slot; a 429 or 503 is retried with exponential backoff.
        delay = RATE_LIMIT_BACKOFF_SECONDS
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            await _wait_for_call_slot()
            try:
                return await real_create(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if not _is_retryable(exc) or attempt == RATE_LIMIT_RETRIES:
                    raise
                wait = min(_retry_after_seconds(exc) or delay, RATE_LIMIT_MAX_WAIT_SECONDS)
                print(f"[gemini] HTTP {getattr(exc, 'status_code', '?')}; retrying in {wait:.0f} s")
                await asyncio.sleep(wait)
                delay *= 2

    client.create = create_with_backoff
    real_close = client.close

    async def close_quietly():
        # A failing close() in a `finally` block must never hide the real error.
        try:
            await real_close()
        except Exception:  # noqa: BLE001
            pass

    client.close = close_quietly
    return client


def last_message_text(result, source: str | None = None) -> str:
    """Pull the final text out of an AutoGen TaskResult (optionally from one agent)."""
    for msg in reversed(result.messages):
        if source is not None and getattr(msg, "source", None) != source:
            continue
        content = getattr(msg, "content", None)
        if isinstance(content, str) and content.strip():
            return content
    return "The agents finished without producing a reply."


def friendly_error(exc: Exception) -> str:
    """Turn an exception into a message that tells the visitor what to do next."""
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ConfigError):
        return "The server has not been configured with a Gemini API key."
    if _is_rate_limited(exc) or "RateLimitError" in text or "429" in text:
        return "The Gemini rate limit has been reached. Please try again in a few minutes."
    if any(s in text for s in ("InternalServerError", "APITimeoutError", "APIConnectionError", "503", "Timeout")):
        return "The Gemini service is currently unavailable or slow to respond. Please try again shortly."
    return "An error occurred while the agents were working. Please try again shortly."


async def run_team(runner, use_lock: bool = True) -> dict:
    """Run `runner()` (an async callable returning str) safely.

    Serialised by a semaphore (waiting at most QUEUE_WAIT_SECONDS), limited to 90 s per run,
    never raises: the response is always {"output": "..."}. Requests that make no model call
    pass use_lock=False so they never wait behind a long run.
    """
    if use_lock:
        try:
            await asyncio.wait_for(_run_lock.acquire(), timeout=QUEUE_WAIT_SECONDS)
        except asyncio.TimeoutError:
            return {"output": "The server is processing other requests. Please try again shortly."}
    try:
        text = await asyncio.wait_for(runner(), timeout=RUN_TIMEOUT_SECONDS)
        return {"output": text}
    except asyncio.TimeoutError:
        return {"output": f"The run was stopped after {RUN_TIMEOUT_SECONDS} seconds. Please try a shorter request."}
    except Exception as exc:  # noqa: BLE001 - friendly message for any failure
        log_error("run_team", exc)
        return {"output": friendly_error(exc)}
    finally:
        if use_lock:
            _run_lock.release()


# ---------- agent3: Trip Planner ----------
def _http_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_weather(city: str, days: int = 3) -> str:
    """Get the daily weather forecast for a city (max/min temperature in C and rain chance)."""
    try:
        days = max(1, min(int(days), 7))
        geo = _http_json(
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({"name": city, "count": 1})
        )
        if not geo.get("results"):
            return f"No location found for '{city}'."
        place = geo["results"][0]
        forecast = _http_json(
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "forecast_days": days,
                    "timezone": "auto",
                }
            )
        )
        d = forecast["daily"]
        lines = [
            f"{d['time'][i]}: {d['temperature_2m_min'][i]}-{d['temperature_2m_max'][i]} C, "
            f"rain chance {d['precipitation_probability_max'][i]}%"
            for i in range(len(d["time"]))
        ]
        return f"Forecast for {place['name']}, {place.get('country', '')}:\n" + "\n".join(lines)
    except Exception as exc:  # noqa: BLE001 - the tool must never crash the team
        return f"Weather lookup failed ({type(exc).__name__}). Use typical seasonal weather instead."


def split_feedback(text: str) -> tuple[str, str | None]:
    """Split the input into (trip request, feedback or None) at 'feedback:'."""
    parts = re.split(r"feedback\s*:", text, maxsplit=1, flags=re.IGNORECASE)
    request = parts[0].strip()
    feedback = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    return request, feedback


def traveller_preferences(request: str) -> list[str]:
    """Pull simple preferences (budget, interests, length) out of the trip request."""
    prefs = []
    if m := re.search(r"(\d+)\s*(?:day|night)s?", request, re.IGNORECASE):
        prefs.append(f"Trip length: {m.group(1)} days")
    if m := re.search(r"\b(cheap|budget|low[- ]budget|mid(?:[- ]?(?:range|budget))?|luxury|high[- ]end)\b", request, re.IGNORECASE):
        prefs.append(f"Budget: {m.group(1)}")
    if m := re.search(r"\b(?:loves?|likes?|enjoys?|into|interested in)\s+([^.;]+)", request, re.IGNORECASE):
        prefs.append(f"Interests: {m.group(1).strip()}")
    return prefs


async def run_agent3(user_input: str) -> str:
    request, feedback = split_feedback(user_input)
    if not request:
        return "Please describe the trip, for example: 3 days in Lisbon in March, mid budget, loves food."

    memory = ListMemory(name="traveller_preferences")
    for pref in traveller_preferences(request) or [f"Request: {request}"]:
        await memory.add(MemoryContent(content=pref, mime_type=MemoryMimeType.TEXT))

    pending_feedback = [feedback] if feedback else []

    def input_func(prompt: str) -> str:
        # Feedback is given once; after that the human approves.
        if pending_feedback:
            return (
                f"Feedback: {pending_feedback.pop()}\n"
                "Reply with the COMPLETE revised day-by-day itinerary (every day), not just a note."
            )
        return "APPROVE"

    client = make_model_client()
    try:
        planner = AssistantAgent(
            "planner",
            model_client=client,
            tools=[get_weather],
            memory=[memory],
            # Gemini's OpenAI endpoint returns an empty reply when AutoGen's reflection call
            # carries tool-call history without tool declarations. Instead, let the agent
            # loop with the tool still declared so it writes the itinerary on turn 2.
            reflect_on_tool_use=False,
            max_tool_iterations=3,
            system_message=(
                "You are a trip planner. First call get_weather once for the destination. After you "
                "receive the forecast, your reply MUST be the complete day-by-day itinerary "
                "(Day 1, Day 2, ...) with morning, afternoon and evening plans, fitting the forecast "
                "and the traveller preferences in memory. Do not just comment on the weather. If the "
                "trip dates are beyond the forecast, say so briefly and use typical seasonal weather. "
                "When the user gives feedback, reply with the full revised itinerary. Never write "
                "the word APPROVE yourself."
            ),
        )
        user = UserProxyAgent("user", input_func=input_func)
        team = RoundRobinGroupChat(
            [planner, user],
            termination_condition=TextMentionTermination("APPROVE", sources=["user"])
            | MaxMessageTermination(8),
        )
        task = (
            f"{request}\n\nPlan this trip: check the weather, then write the full day-by-day "
            "itinerary with morning, afternoon and evening for every day."
        )
        result = await team.run(task=task)
        return last_message_text(result, source="planner")
    finally:
        await client.close()


# ---------- safety check for model-written code (agents 4 and 9) ----------
# LocalCommandLineCodeExecutor is NOT a sandbox: code runs as the server's user. This is a
# best-effort AST allowlist that blocks the obvious ways out (other modules, shell, eval/exec,
# file access outside a plain file name, dunder tricks) before any code runs. The 30 s
# timeout and the temp working folder are the remaining guards.
SAFE_MODULES = {
    "csv", "statistics", "collections", "math", "itertools", "functools", "operator", "re", "json",
    "string", "decimal", "fractions", "datetime", "calendar", "random", "heapq", "bisect", "typing",
    "dataclasses", "enum", "io", "textwrap", "unicodedata", "ipaddress", "numbers", "copy",
    "urllib.parse",
}
BANNED_CALLS = {
    "eval", "exec", "compile", "__import__", "input", "breakpoint", "exit", "quit",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "help",
}
BANNED_ATTRS = {"open", "FileIO", "open_code", "system", "popen"}
SAFE_DUNDERS = {
    "__init__", "__name__", "__eq__", "__lt__", "__le__", "__gt__", "__ge__", "__hash__", "__repr__",
    "__str__", "__len__", "__iter__", "__next__", "__contains__", "__getitem__", "__setitem__",
    "__enter__", "__exit__", "__post_init__", "__call__",
}
SAFE_OPEN_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}$")


def unsafe_code_reason(code: str, allow_open: bool, extra_modules: tuple[str, ...] = ()) -> str | None:
    """Return why `code` must not run, or None if it looks fine."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None  # it cannot run; Python will report the syntax error itself
    allowed = SAFE_MODULES | set(extra_modules)

    def module_ok(name: str) -> bool:
        return name in allowed or name.split(".")[0] in allowed

    ok_open: set[int] = set()
    for node in ast.walk(tree):  # parents are visited before their children
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not module_ok(alias.name):
                    return f"importing '{alias.name}' is not allowed (allowed: csv, statistics, collections, math, re, json, ...)"
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module or not module_ok(node.module):
                return f"importing from '{'.' * node.level}{node.module or ''}' is not allowed"
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in BANNED_CALLS:
                return f"calling {func.id}() is not allowed"
            if isinstance(func, ast.Name) and func.id == "open":
                if not allow_open:
                    return "opening files is not allowed here"
                first = node.args[0] if node.args else None
                if not (isinstance(first, ast.Constant) and isinstance(first.value, str) and SAFE_OPEN_NAME.match(first.value)):
                    return "open() may only use a plain file name such as 'data.csv'"
                mode = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg == "mode"), None)
                if mode is not None and not (isinstance(mode, ast.Constant) and mode.value in ("r", "rt")):
                    return "files may only be opened for reading"
                if any(k.arg == "opener" for k in node.keywords):
                    return "open(opener=...) is not allowed"
                ok_open.add(id(func))
        elif isinstance(node, ast.Name):
            if node.id == "open" and id(node) not in ok_open:
                return "open may only be called directly"
            if node.id.startswith("__") and node.id != "__name__":
                return f"using '{node.id}' is not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                return f"using .{node.attr} is not allowed"
            if node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in SAFE_DUNDERS:
                return f"using .{node.attr} is not allowed"
    return None


class SafeCodeExecutorAgent(CodeExecutorAgent):
    """CodeExecutorAgent that refuses unsafe Python and never runs shell blocks."""

    async def execute_code_block(self, code_blocks, cancellation_token):
        for block in code_blocks:
            reason = unsafe_code_reason(block.code, allow_open=True)
            if reason:
                return CodeResult(
                    exit_code=1,
                    output=(
                        f"The script was BLOCKED by the safety check and did not run: {reason}. "
                        "Use only csv, statistics, collections, math and open('data.csv') for reading."
                    ),
                )
        return await super().execute_code_block(code_blocks, cancellation_token)


# ---------- agent4: Data Analyst ----------
MAX_CSV_CHARS = 50_000
CODE_TIMEOUT_SECONDS = 30


def split_question_and_csv(text: str) -> tuple[str, str]:
    """Split 'question \\n CSV: \\n csv text' into (question, csv)."""
    parts = re.split(r"^[ \t]*CSV[ \t]*:[ \t]*$", text, maxsplit=1, flags=re.IGNORECASE | re.MULTILINE)
    if len(parts) < 2:
        return text.strip(), ""
    return parts[0].strip(), parts[1].strip()


def strip_done(text: str) -> str:
    return re.sub(r"\bDONE\b[.!]?", "", text).strip()


async def run_agent4(user_input: str) -> str:
    from autogen_agentchat.agents import CodeExecutorAgent
    from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor

    question, csv_text = split_question_and_csv(user_input)
    if not question or not csv_text:
        return (
            "Please send a question, then a line containing only 'CSV:', then the CSV data. For example:\n"
            "Which region earned the most?\nCSV:\nregion,sales\nNorth,100\nSouth,250"
        )
    if len(csv_text) > MAX_CSV_CHARS:
        return f"The CSV data exceeds the limit of {MAX_CSV_CHARS:,} characters."

    preview = "\n".join(csv_text.splitlines()[:4])
    client = make_model_client()
    # Fresh temp dir per run; ignore_cleanup_errors because Windows may hold files briefly.
    with tempfile.TemporaryDirectory(prefix="agent4_", ignore_cleanup_errors=True) as work_dir:
        (Path(work_dir) / "data.csv").write_text(csv_text + "\n", encoding="utf-8")
        executor = LocalCommandLineCodeExecutor(work_dir=work_dir, timeout=CODE_TIMEOUT_SECONDS)
        try:
            coder = AssistantAgent(
                "coder",
                model_client=client,
                system_message=(
                    "You are a Python data analyst. Write ONE complete Python script in a ```python "
                    "code block that answers the question using the file 'data.csv' in the current "
                    "folder. Use ONLY the standard library (csv, statistics, collections); no pandas "
                    "or other packages. Convert numeric columns with float(). Print every computed "
                    "figure clearly with labels. Keep any text outside the code block to one sentence. "
                    "If you are told the code failed, reply with the complete corrected script."
                ),
            )
            runner = SafeCodeExecutorAgent("executor", code_executor=executor, supported_languages=["python"])
            analyst = AssistantAgent(
                "analyst",
                model_client=client,
                system_message=(
                    "You review the output of the executor. If the output shows an error, a "
                    "traceback, a BLOCKED message, 'No code blocks found', or is empty, reply with ONE "
                    "short sentence telling the coder what to fix (Python code block only), and do NOT "
                    "write DONE. If the code ran successfully, reply with (1) the "
                    "computed figures exactly as printed, as a short list, then (2) a plain-English "
                    "summary that answers the question in 2-3 sentences, then end with the word DONE."
                ),
            )
            team = RoundRobinGroupChat(
                [coder, runner, analyst],
                termination_condition=TextMentionTermination("DONE", sources=["analyst"])
                | MaxMessageTermination(8),
            )
            task = (
                f"Question: {question}\n\nThe data is in 'data.csv'. First rows:\n{preview}"
            )
            result = await team.run(task=task)
        finally:
            await client.close()
            try:
                await executor.stop()
            except Exception:  # noqa: BLE001 - never hide the real error
                pass

    for msg in reversed(result.messages):
        if msg.source == "analyst" and isinstance(getattr(msg, "content", None), str) and "DONE" in msg.content:
            return strip_done(msg.content)
    last_run = last_message_text(result, source="executor")
    return (
        "The analysis could not be completed within the message limit. Last program output:\n"
        + last_run[-800:]
    )


# ---------- agent5: Support Desk (Swarm) ----------
ORDERS = {
    "A-1041": {"item": "Wireless headphones", "status": "Shipped, arriving 2026-12-14", "total": 89.99},
    "A-1042": {"item": "Running shoes", "status": "Out for delivery today", "total": 120.00},
    "A-1043": {"item": "Coffee grinder", "status": "Delivered on 2026-12-02", "total": 45.50},
    "A-1044": {"item": "Laptop stand", "status": "Processing, ships within 2 days", "total": 64.00},
    "A-1045": {"item": "Desk lamp", "status": "Delivered on 2026-11-28", "total": 32.75},
}

FAQ_TEXT = [
    "Returns: items can be returned within 30 days of delivery if unused and in original packaging.",
    "Refunds: refunds go back to the original payment method in 5-7 business days. Every refund needs staff approval first.",
    "Shipping: standard shipping takes 3-5 business days; express takes 1-2 business days. Shipping is free over $50.",
    "Payment: we accept Visa, Mastercard, PayPal and Apple Pay.",
    "Support hours: Monday to Friday, 9:00 to 17:00 (UTC). Replies by email usually arrive within one business day.",
]

ORDER_ID_RE = re.compile(r"\b[A-Za-z]-\d{3,6}\b")


def lookup_order(order_id: str) -> str:
    """Look up an order by id (for example A-1042) and return its item, status and total."""
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return f"No order found with id '{order_id}'."
    return f"Order {order_id.strip().upper()}: {order['item']}, status: {order['status']}, total: ${order['total']:.2f}."


def issue_refund(order_id: str) -> str:
    """Issue a refund for an order. Only call this after staff approval."""
    oid = order_id.strip().upper()
    order = ORDERS.get(oid)
    if not order:
        return f"No order found with id '{order_id}', so no refund was issued."
    return f"Refund of ${order['total']:.2f} for order {oid} has been issued. It will reach the original payment method in 5-7 business days."


async def run_agent5(user_input: str) -> str:
    text = user_input.strip()
    if not text:
        return "Please ask about an order (for example: Where is order A-1042?), a store policy or a refund."

    # Approval path: no model needed, just issue the refund.
    if re.match(r"APPROVE\s+REFUND\b", text, re.IGNORECASE):
        m = ORDER_ID_RE.search(text)
        if not m:
            return "Please include the order id, for example: APPROVE REFUND A-1042"
        return issue_refund(m.group(0))

    from autogen_agentchat.base import Handoff
    from autogen_agentchat.conditions import HandoffTermination, TextMessageTermination
    from autogen_agentchat.messages import HandoffMessage
    from autogen_agentchat.teams import Swarm

    faq_memory = ListMemory(name="faq")
    for line in FAQ_TEXT:
        await faq_memory.add(MemoryContent(content=line, mime_type=MemoryMimeType.TEXT))

    client = make_model_client()
    try:
        triage = AssistantAgent(
            "triage",
            model_client=client,
            handoffs=["orders", "faq", "refund"],
            system_message=(
                "You are the triage agent of a support desk. Never answer questions yourself. "
                "Hand off immediately: order status, tracking or order details -> orders; "
                "policies, shipping, returns, payment, opening hours -> faq; "
                "refund or money-back requests -> refund. If the message is a greeting or unclear, "
                "reply with one short sentence asking how you can help."
            ),
        )
        orders = AssistantAgent(
            "orders",
            model_client=client,
            tools=[lookup_order],
            reflect_on_tool_use=False,  # see agent3: Gemini returns empty text after reflection
            max_tool_iterations=3,
            system_message=(
                "You are the orders specialist. Use lookup_order with the order id the customer gave, "
                "then reply to the customer in 1-3 friendly sentences using only the tool result. "
                "If there is no order id, ask for it."
            ),
        )
        faq = AssistantAgent(
            "faq",
            model_client=client,
            memory=[faq_memory],
            system_message=(
                "You are the FAQ specialist. Answer in 1-3 sentences using ONLY the FAQ in memory. "
                "If the answer is not there, say you are not sure and suggest emailing support."
            ),
        )
        refund = AssistantAgent(
            "refund",
            model_client=client,
            tools=[lookup_order],
            handoffs=[Handoff(target="user", message="Refund needs staff approval.")],
            reflect_on_tool_use=False,
            max_tool_iterations=3,
            system_message=(
                "You are the refund specialist. You can NEVER issue a refund yourself. If the "
                "customer gave no order id, ask for it in one sentence. Otherwise call lookup_order; "
                "if the order does not exist, say so in one sentence. If it exists, hand off to the "
                "user so staff can approve the refund."
            ),
        )
        team = Swarm(
            [triage, orders, faq, refund],
            termination_condition=HandoffTermination(target="user")
            | TextMessageTermination("triage")
            | TextMessageTermination("orders")
            | TextMessageTermination("faq")
            | TextMessageTermination("refund")
            | MaxMessageTermination(8),
        )
        result = await team.run(task=text)
    finally:
        await client.close()

    last = result.messages[-1] if result.messages else None
    if isinstance(last, HandoffMessage) and last.target == "user":
        oid = next(
            (m.group(0).upper() for m in ORDER_ID_RE.finditer(text) if m.group(0).upper() in ORDERS), None
        )
        if oid:
            return (
                f"Refund of ${ORDERS[oid]['total']:.2f} for order {oid} is pending approval. "
                f"Send: APPROVE REFUND {oid}"
            )
        return "A refund requires staff approval, but no valid order number was found. Please provide the order number."
    return support_reply(result)


def support_reply(result) -> str:
    """Best reply from a support run: the last non-empty specialist text, else the last tool result.

    Gemini sometimes returns an empty message right after a tool result; the tool result
    (already a plain sentence) is a safe answer in that case.
    """
    from autogen_agentchat.messages import ToolCallExecutionEvent

    for msg in reversed(result.messages):
        if msg.source == "user":
            continue
        if isinstance(msg, ToolCallExecutionEvent):
            ok = [r.content for r in msg.content if not r.is_error]
            if ok:
                return "\n".join(ok)
            continue
        content = getattr(msg, "content", None)
        if type(msg).__name__ in ("TextMessage", "ToolCallSummaryMessage") and isinstance(content, str) and content.strip():
            return content
    return "No answer could be determined. Please rephrase the question."


# ---------- agent7: Content Studio (GraphFlow) ----------
DEFAULT_BRAND_VOICE = [
    "Brand voice: clear, friendly and confident. Short sentences. No hype, no unverifiable claims.",
    "Always speak to the reader as 'you' and end with one clear call to action.",
]


def _msg_text(msg) -> str:
    content = getattr(msg, "content", "")
    return content if isinstance(content, str) else str(content)


def brand_voice_from_brief(brief: str) -> list[str]:
    voice = []
    if m := re.search(r"(?:tone(?:\s+of\s+voice)?|voice)\s*[:\-]?\s*([^.\n]+)", brief, re.IGNORECASE):
        voice.append(f"Requested tone of voice for this campaign: {m.group(1).strip()}")
    return voice + DEFAULT_BRAND_VOICE


async def run_agent7(user_input: str) -> str:
    from autogen_agentchat.agents import MessageFilterAgent, MessageFilterConfig, PerSourceFilter
    from autogen_agentchat.teams import DiGraphBuilder, GraphFlow

    brief, feedback = split_feedback(user_input)
    if not brief:
        return "Please send a campaign brief: the product, the audience and the tone of voice."

    memory = ListMemory(name="brand_voice")
    for line in brand_voice_from_brief(brief):
        await memory.add(MemoryContent(content=line, mime_type=MemoryMimeType.TEXT))

    # Gemini ignores the role prompt when AutoGen appends memory as a 2nd system message, so read
    # the brand voice back out of ListMemory and merge it into each agent's single system message.
    voice_text = "BRAND VOICE (from memory):\n" + "\n".join(
        f"- {item.content}" for item in (await memory.query("")).results
    )

    state = {"searches": 0}
    pending_feedback = [feedback] if feedback else []

    def web_search(query: str) -> str:
        """Search the web (DuckDuckGo) and return the top results as short notes."""
        state["searches"] += 1
        try:
            from concurrent.futures import ThreadPoolExecutor
            from ddgs import DDGS

            # Search engines can be slow or blocked; never let the search eat the 90 s budget.
            pool = ThreadPoolExecutor(max_workers=1)
            future = pool.submit(lambda: DDGS(timeout=8).text(query, max_results=5, backend="auto"))
            try:
                hits = future.result(timeout=25)
            finally:
                pool.shutdown(wait=False)
            if not hits:
                return "No search results found. Do not state specific facts you cannot support."
            return "Search results for '" + query + "':\n" + "\n".join(
                f"- {h.get('title', '')}: {h.get('body', '')} ({h.get('href', '')})" for h in hits
            )
        except Exception as exc:  # noqa: BLE001
            return f"Search failed ({type(exc).__name__}). Do not state specific facts you cannot support."

    def approver_input(prompt: str) -> str:
        if pending_feedback:
            return (
                f"Feedback: {pending_feedback.pop()}\n"
                "Editor: reply with the COMPLETE revised content pack (all three sections)."
            )
        return "APPROVE"

    def wants_refetch(msg) -> bool:
        # One extra research round only: state['searches'] is 1 after the first round.
        return "FACTS MISSING" in _msg_text(msg) and state["searches"] < 2

    client = make_model_client()
    try:
        researcher = AssistantAgent(
            "researcher",
            model_client=client,
            tools=[web_search],
            reflect_on_tool_use=False,  # the search results themselves are the notes (1 model call)
            max_tool_iterations=1,
            system_message=(
                "You are the researcher. Call web_search exactly ONCE with a short query about the "
                "product and audience in the brief. If the editor reported FACTS MISSING, search for "
                "those missing facts instead. Do nothing else."
            ),
        )

        def writer(name: str, instructions: str):
            agent = AssistantAgent(
                name,
                model_client=client,
                system_message=(
                    f"{instructions} Write ONLY this deliverable; the other teammates write the rest, "
                    "so never write their parts. Use only facts from the brief and the research "
                    f"notes. No preamble.\n\n{voice_text}"
                ),
            )
            # Each writer sees only the brief and the latest research, not the other writers.
            return MessageFilterAgent(
                name=name,
                wrapped_agent=agent,
                filter=MessageFilterConfig(
                    per_source=[
                        PerSourceFilter(source="user", position="first", count=1),
                        PerSourceFilter(source="researcher", position="last", count=1),
                    ]
                ),
            )

        copywriter = writer("copywriter", "You are the copywriter. Write a blog post of about 250 words with a headline.")
        seo = writer(
            "seo_strategist",
            "You are the SEO strategist. Write one SEO title (max 60 characters), a meta description "
            "(max 155 characters) and 8 keywords.",
        )
        social = writer(
            "social_writer",
            "You are the social writer. Write 3 posts: one for LinkedIn, one for X (max 280 characters) "
            "and one Instagram caption with hashtags.",
        )
        editor = AssistantAgent(
            "editor",
            model_client=client,
            system_message=(
                f"{voice_text}\n\nYou are the editor. Combine the copywriter's blog post, the seo_strategist's SEO "
                "title and keywords, and the social_writer's posts into the final content pack. Your "
                "reply MUST start with '## Blog copy' and contain exactly these three sections: "
                "'## Blog copy', '## SEO title and keywords', '## Social posts'. Check "
                "claims against the research notes, remove unsupported claims and keep the brand voice. "
                "Only if a KEY fact is missing from the research, reply with ONLY: "
                "'FACTS MISSING: <what is missing>'. When you receive feedback, reply with the complete "
                "revised pack."
            ),
        )
        approver = UserProxyAgent("approver", input_func=approver_input)
        # GraphFlow needs a leaf node; this one makes no model call.
        publisher = UserProxyAgent("publisher", input_func=lambda prompt: "Approved.")

        def is_approval(msg) -> bool:
            return _msg_text(msg).strip().upper().startswith("APPROVE")

        g = DiGraphBuilder()
        for agent in (researcher, copywriter, seo, social, editor, approver, publisher):
            g.add_node(agent)
        for w in (copywriter, seo, social):
            g.add_edge(researcher, w)  # fan-out
            g.add_edge(w, editor, activation_group="drafts", activation_condition="all")  # fan-in
        g.add_edge(editor, researcher, condition=wants_refetch, activation_group="refetch", activation_condition="any")
        g.add_edge(editor, approver, condition=lambda m: not wants_refetch(m))
        g.add_edge(
            approver,
            editor,
            condition=lambda m: not is_approval(m),
            activation_group="feedback",
            activation_condition="any",
        )
        g.add_edge(approver, publisher, condition=is_approval)
        g.set_entry_point(researcher)

        flow = GraphFlow(
            participants=g.get_participants(),
            graph=g.build(),
            termination_condition=MaxMessageTermination(20),
        )
        result = await flow.run(task=brief)
    finally:
        await client.close()

    return content_pack(result)


def content_pack(result) -> str:
    """The editor's last real pack; if the editor never produced one, stitch the drafts together."""
    from autogen_agentchat.messages import BaseChatMessage

    for msg in reversed(result.messages):
        if not isinstance(msg, BaseChatMessage):  # skip events such as memory queries
            continue
        text = _msg_text(msg)
        if msg.source == "editor" and text.strip() and "FACTS MISSING" not in text:
            return text
    parts = []
    for source, title in (
        ("copywriter", "Blog copy"),
        ("seo_strategist", "SEO title and keywords"),
        ("social_writer", "Social posts"),
    ):
        text = last_message_text(result, source=source)
        if "without producing" not in text:
            parts.append(f"## {title}\n{text}")
    return "\n\n".join(parts) or "The content pack could not be assembled. Please try again."


# ---------- agent9: Feature Factory (GraphFlow) ----------
MAX_TEST_LOOPS = 3  # tests fail -> back to the coder
MAX_REVIEW_LOOPS = 2  # reviewer asks for changes -> back to the coder
MAX_FILE_CHARS = 20_000
SAFE_FILENAME = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,39}$")
WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
WORKDIR_MAX_AGE_SECONDS = 6 * 3600


def prune_old_workdirs(prefix: str = "agent9_") -> None:
    """Delete our own old agent9_* temp folders (only direct children of the temp dir)."""
    now = time.time()
    for folder in Path(tempfile.gettempdir()).glob(prefix + "*"):
        try:
            if folder.is_dir() and not folder.is_symlink() and now - folder.stat().st_mtime > WORKDIR_MAX_AGE_SECONDS:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass
# Fixed, trusted script (not model-written). Success is decided here, not by whatever the test
# file prints: it passes only if the file runs without an exception, has real assertions, and
# every test_* function it defines (called or not) completes.
RUN_TESTS_CODE = (
    "import ast, os, runpy, sys\n"
    "if not os.path.exists('test_solution.py') or not os.path.exists('solution.py'):\n"
    "    print('solution.py or test_solution.py is missing'); sys.exit(2)\n"
    "asserts = sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(open('test_solution.py', encoding='utf-8').read())))\n"
    "if asserts < 3:\n"
    "    print('test_solution.py needs at least 3 assert statements, found', asserts); sys.exit(3)\n"
    "ns = runpy.run_path('test_solution.py', run_name='__main__')\n"
    "for name, fn in list(ns.items()):\n"
    "    if name.startswith('test_') and callable(fn):\n"
    "        fn()\n"
    "print('ALL TESTS PASSED (%d asserts)' % asserts)\n"
)


def make_project_tools(work_dir: str):
    """write_file / read_file limited to plain filenames inside work_dir."""
    root = Path(work_dir)

    def _path(filename: str) -> Path | None:
        name = filename.strip()
        if not SAFE_FILENAME.match(name) or Path(name).suffix not in (".py", ".md", ".txt"):
            return None
        if Path(name).stem.upper() in WINDOWS_RESERVED_NAMES:  # e.g. con.py is a device, not a file
            return None
        return root / name

    def write_file(filename: str, content: str) -> str:
        """Write a project file (.py, .md or .txt, no folders). Overwrites the file. Returns the saved text."""
        path = _path(filename)
        if path is None:
            return f"Refused: '{filename}' is not an allowed file name (use e.g. solution.py)."
        if len(content) > MAX_FILE_CHARS:
            return f"Refused: file is longer than {MAX_FILE_CHARS} characters."
        if path.suffix == ".py":
            # These files are executed later by the test runner, so this is the only place to check them.
            reason = unsafe_code_reason(content, allow_open=False, extra_modules=("solution",))
            if reason:
                return f"Refused: {path.name} was NOT saved because the safety check failed: {reason}."
        path.write_text(content, encoding="utf-8")
        # Echo the content so the next agent in the graph can see exactly what was saved.
        return f"Saved {path.name}:\n{content}"

    def read_file(filename: str) -> str:
        """Read a project file from the project folder."""
        path = _path(filename)
        if path is None or not path.exists():
            return f"File '{filename}' not found."
        return path.read_text(encoding="utf-8")

    return write_file, read_file


def _tests_passed(text: str) -> bool:
    return "ALL TESTS PASSED" in text and "exited with an error" not in text


async def run_agent9(user_input: str) -> str:
    from autogen_agentchat.agents import CodeExecutorAgent
    from autogen_agentchat.messages import BaseChatMessage
    from autogen_agentchat.teams import DiGraphBuilder, GraphFlow
    from autogen_core.code_executor import CodeBlock
    from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor

    request = user_input.strip()
    if not request:
        return "Please describe a feature, for example: Add a function that validates email addresses."

    # Kept on disk (not deleted) so the state-file path in the answer stays valid.
    prune_old_workdirs()
    work_dir = tempfile.mkdtemp(prefix="agent9_")
    write_file, read_file = make_project_tools(work_dir)
    executor = LocalCommandLineCodeExecutor(work_dir=work_dir, timeout=CODE_TIMEOUT_SECONDS)

    class TestRunnerAgent(CodeExecutorAgent):
        """CodeExecutorAgent that always runs the real test file instead of code found in chat."""

        async def extract_code_blocks_from_messages(self, messages):
            return [CodeBlock(code=RUN_TESTS_CODE, language="python")]

    # Loop gates: each decision is made once per message id, so evaluating an edge
    # condition more than once can never burn an extra loop.
    gates: dict[str, dict[str, bool]] = {}

    def gate(name: str, msg, limit: int) -> bool:
        decisions = gates.setdefault(name, {})
        if msg.id not in decisions:
            decisions[msg.id] = sum(decisions.values()) < limit
        return decisions[msg.id]

    def tests_failed_retry(m) -> bool:
        return not _tests_passed(_msg_text(m)) and gate("tests", m, MAX_TEST_LOOPS)

    def tests_passed(m) -> bool:
        return _tests_passed(_msg_text(m))

    def wants_changes(m) -> bool:
        return "CHANGES NEEDED" in _msg_text(m).upper() and gate("review", m, MAX_REVIEW_LOOPS)

    client = make_model_client()
    try:
        def agent(name: str, prompt: str, tools=None) -> AssistantAgent:
            return AssistantAgent(
                name,
                model_client=client,
                tools=tools,
                reflect_on_tool_use=False,  # one model call per turn; write_file echoes its content
                max_tool_iterations=1,
                system_message=prompt,
            )

        planner = agent(
            "planner",
            "You are the planner. Turn the feature request into a short plan: the exact function "
            "name(s) and signature(s), then a numbered list of 5-7 DECISIVE rules, each stating "
            "exactly what returns what (with one concrete example input per rule). Keep the scope "
            "small: only rules the request clearly needs, so tests and code cannot disagree. "
            "Python standard library only. No code.",
        )
        test_writer = agent(
            "test_writer",
            "You are the test writer. Write the tests FIRST, before any solution exists. Call "
            "write_file exactly once with filename 'test_solution.py'. Use plain assert statements "
            "only (no pytest, no unittest). Start with 'from solution import <the function names>'. "
            "Write 6 to 8 assert statements, one per rule in the plan, using the plan's own "
            "examples. Every assertion must follow the plan EXACTLY and must agree with every other "
            "assertion: never assert behaviour the plan does not state, and never test the same "
            "input twice with different expectations. Put the asserts at the top level of the file "
            "(not inside functions).",
            [write_file],
        )
        coder = agent(
            "coder",
            "You are the coder. Call write_file exactly once with filename 'solution.py' and the "
            "COMPLETE file content. Python standard library only; use the exact function names from "
            "the plan and tests. If tests failed or the reviewer asked for changes, fix the problems "
            "and write the complete file again.",
            [write_file],
        )
        runner = TestRunnerAgent("test_runner", code_executor=executor, supported_languages=["python"])
        security = agent(
            "security_reviewer",
            "You are the security reviewer. Read solution.py from the thread. Check for unsafe eval/exec, "
            "shell or file access, injection and catastrophic regular expressions. Reply with a "
            "short list of findings, or 'SECURITY: PASS'. Max 5 lines.",
        )
        reviewer = agent(
            "reviewer",
            "You are the code reviewer. Consider the code, the passing tests and the security "
            "findings. Reply with exactly one line starting with 'APPROVED' or 'CHANGES NEEDED:' "
            "followed by the specific changes. Request changes only for real bugs, missing edge cases "
            "or security problems.",
        )
        doc_writer = agent(
            "doc_writer",
            "You are the doc writer. Call write_file exactly once with filename 'README.md': a short "
            "README with what the function does, its signature, 2 usage examples and the edge cases.",
            [write_file],
        )
        final_approver = UserProxyAgent("final_approver", input_func=lambda prompt: "APPROVE")

        g = DiGraphBuilder()
        for a in (planner, test_writer, coder, runner, security, reviewer, doc_writer, final_approver):
            g.add_node(a)
        g.add_edge(planner, test_writer)
        g.add_edge(test_writer, coder, activation_group="first_draft", activation_condition="any")
        g.add_edge(coder, runner)
        g.add_edge(runner, coder, condition=tests_failed_retry, activation_group="fix_tests", activation_condition="any")
        g.add_edge(runner, security, condition=tests_passed)
        g.add_edge(security, reviewer)
        g.add_edge(reviewer, coder, condition=wants_changes, activation_group="fix_review", activation_condition="any")
        g.add_edge(reviewer, doc_writer, condition=lambda m: not wants_changes(m))
        g.add_edge(doc_writer, final_approver)
        g.set_entry_point(planner)

        flow = GraphFlow(
            participants=g.get_participants(),
            graph=g.build(),
            termination_condition=MaxMessageTermination(40),
        )
        result = await flow.run(task=request)
        state = await flow.save_state()
    finally:
        await client.close()
        try:
            await executor.stop()
        except Exception:  # noqa: BLE001 - never hide the real error
            pass

    state_path = Path(work_dir) / "state.json"
    state_path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")

    chat = [m for m in result.messages if isinstance(m, BaseChatMessage)]
    last_run = next((_msg_text(m) for m in reversed(chat) if m.source == "test_runner"), "")
    last_review = next((_msg_text(m) for m in reversed(chat) if m.source == "reviewer"), "")
    if not last_run:
        status = "Tests never ran."
    elif not _tests_passed(last_run):
        status = f"Tests are STILL FAILING after {MAX_TEST_LOOPS} fix attempts. Last test output:\n{last_run[-600:]}"
    elif "CHANGES NEEDED" in last_review.upper():
        status = f"Tests pass, but the reviewer still had concerns: {last_review.strip()[:300]}"
    else:
        status = "Tests pass and the reviewer approved."

    def section(title: str, filename: str, lang: str) -> str:
        body = read_file(filename)
        if body.startswith("File '") and body.endswith("not found."):
            body = "(not produced in this run)"
        fence = f"```{lang}\n{body}\n```" if lang else body
        return f"## {title}\n{fence}"

    return "\n\n".join(
        [
            f"## Status\n{status}",
            section("Final code (solution.py)", "solution.py", "python"),
            section("Tests (test_solution.py)", "test_solution.py", "python"),
            section("Docs (README.md)", "README.md", ""),
            f"## State file\n{state_path}",
        ]
    )


# ---------- dashboard (GET /) ----------
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoGen Multi-Agent Projects</title>
<style>
  :root {
    --bg: #f8fafc; --card: #ffffff; --accent: #0284c7; --accent2: #7c3aed;
    --text: #1e293b; --muted: #64748b; --warn: #d97706; --ok: #059669; --err: #dc2626;
    --ink: #1A1A1A; --charcoal: #2E2D2F; --brand: #5F7488; --brand-d: #3B4D5E;
    --brand-l: #C5D0D9; --tint: #F6F6F7; --line: #E4E4E7;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html { scroll-behavior: smooth; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top left, #e0f2fe, var(--bg) 60%) fixed;
    color: var(--text); min-height: 100vh; display: flex; justify-content: center;
    padding: 40px 16px 80px;
  }
  main { width: 100%; max-width: 980px; }
  h1 {
    font-size: clamp(1.9rem, 5vw, 2.9rem); margin-bottom: 8px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  h2 { font-size: 1.4rem; margin: 40px 0 16px; }
  .subtitle { color: var(--muted); margin-bottom: 28px; line-height: 1.6; }
  .fade { opacity: 0; transform: translateY(14px); transition: opacity 0.8s ease, transform 0.8s ease; }
  .fade.visible { opacity: 1; transform: none; }
  .card {
    background: var(--card); border: 1px solid #e2e8f0; border-left: 4px solid var(--accent);
    border-radius: 12px; padding: 18px 22px; margin-bottom: 16px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
  }
  .card h3 { margin-bottom: 8px; color: var(--accent); font-size: 1.1rem; display: flex; align-items: center; }
  .card p, .card li { line-height: 1.6; }
  .card ul { padding-left: 20px; }
  .card.project { border-left-color: var(--accent2); }
  .card.project h3 { color: var(--accent2); }
  .card.info { border-left-color: var(--ok); }
  .card.info h3 { color: var(--ok); }
  code, pre { font-family: var(--mono); background: #f1f5f9; border-radius: 8px; }
  code { padding: 2px 6px; font-size: 0.9em; color: #0369a1; }
  pre { padding: 14px 16px; margin-top: 10px; overflow-x: auto; font-size: 0.9rem; line-height: 1.5; color: #0f172a; border: 1px solid #e2e8f0; }
  .step-num {
    display: inline-flex; align-items: center; justify-content: center; flex: none;
    width: 28px; height: 28px; border-radius: 50%; background: var(--accent2);
    color: #ffffff; font-weight: 700; font-size: 0.9rem; margin-right: 10px;
  }
  .meta { color: var(--muted); margin-bottom: 12px; }
  .level { font-weight: 600; color: var(--text); margin-right: 8px; }
  .row { margin-bottom: 12px; }
  .row b, .io b, label b { display: block; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 6px; }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill { background: #f5f3ff; color: #5b21b6; border: 1px solid #ddd6fe; padding: 3px 10px; border-radius: 999px; font-size: 0.82rem; }
  .io { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
  .io > div { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 14px; }
  .diagram { overflow-x: auto; margin: 4px 0 16px; padding: 8px 0; border-top: 1px solid #eef2f7; border-bottom: 1px solid #eef2f7; }
  textarea {
    width: 100%; font-family: var(--mono); font-size: 0.9rem; line-height: 1.5;
    padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; resize: vertical; color: var(--text);
  }
  textarea:focus { outline: 2px solid #c4b5fd; border-color: var(--accent2); }
  .actions { display: flex; align-items: center; gap: 12px; margin-top: 10px; flex-wrap: wrap; }
  button {
    background: linear-gradient(90deg, var(--accent), var(--accent2)); color: #ffffff; border: 0;
    border-radius: 8px; padding: 9px 18px; font-weight: 600; font-size: 0.95rem; cursor: pointer;
  }
  button:disabled { opacity: 0.6; cursor: progress; }
  .status { color: var(--muted); font-size: 0.9rem; }
  .status.error { color: var(--err); }
  .spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid #ddd6fe; border-top-color: var(--accent2); border-radius: 50%; animation: spin 0.8s linear infinite; vertical-align: -2px; margin-right: 6px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .output { white-space: pre-wrap; word-wrap: break-word; max-height: 520px; overflow-y: auto; }
  .output.error { border-color: #fecaca; background: #fef2f2; color: #991b1b; }
  /* Flow diagrams (from the project reference) */
  .fc { width: 100%; height: auto; display: block; overflow: visible; min-width: 640px; }
  .nb-tint { fill: var(--tint); stroke: var(--line); stroke-width: 1.5; }
  .nb-dark { fill: var(--charcoal); }
  .nb-brand { fill: var(--brand); }
  .nb-ghost { fill: #fff; stroke: var(--brand); stroke-width: 1.6; stroke-dasharray: 5 4; }
  .nb-group { fill: rgba(95,116,136,.05); stroke: var(--brand-l); stroke-width: 1.4; }
  .lb { font-size: 14.5px; font-weight: 700; fill: var(--ink); }
  .lb-dark, .lb-brand { fill: #fff; }
  .lb-ghost { fill: var(--brand-d); }
  .sb { font-size: 10.5px; font-family: var(--mono); fill: var(--muted); }
  .sb-brand { fill: #E3E9EE; }
  .sb-dark { fill: #cfcfd2; }
  .el { font-size: 11.5px; font-weight: 600; fill: var(--brand-d); paint-order: stroke; stroke: #fff; stroke-width: 4px; stroke-linejoin: round; }
  .fc-l { fill: none; stroke: var(--brand); stroke-width: 1.8; stroke-linejoin: round; stroke-linecap: round; }
  .pulse { fill: none; stroke: var(--brand-d); stroke-width: 2.4; stroke-linecap: round; stroke-dasharray: 1 22; opacity: 0; }
  .fade .fc-n { opacity: 0; transition: opacity .5s ease; transition-delay: calc(.4s + var(--i,0)*60ms); }
  .fade.visible .fc-n { opacity: 1; }
  .fade.visible .pulse { opacity: .75; animation: fl 2.8s linear infinite; animation-delay: calc(2s + var(--i,0)*60ms); }
  @keyframes fl { to { stroke-dashoffset: -23; } }
  @media (max-width: 680px) { .io { grid-template-columns: 1fr; } }
  @media (prefers-reduced-motion: reduce) {
    .fade, .fade .fc-n { transition: none; opacity: 1; transform: none; }
    .pulse { display: none; }
  }
</style>
</head>
<body>
<main>
  <h1 class="fade">AutoGen Multi-Agent Projects</h1>
  <p class="subtitle fade">This service runs five AutoGen multi-agent projects on Google Gemini. Each project below states the AutoGen concepts it demonstrates, the input it expects and the output it returns. Edit the input and select Run to call the corresponding endpoint.</p>

  <div class="card info fade">
    <h3>Request and response format</h3>
    <p>Every project accepts a <strong>POST</strong> request with a JSON body <code>{"input": "..."}</code> and returns <code>{"output": "..."}</code>. A health check is available at <code>GET /health</code>.</p>
    <p>Runs are processed one at a time and may take up to 90 seconds. Requests are spaced to respect the Gemini free-tier rate limits.</p>
  </div>

  <h2 class="fade">Projects</h2>

  <section class="card project fade" id="agent3">
    <h3><span class="step-num">3</span>Trip Planner with Human Feedback</h3>
    <p class="meta"><span class="level">Beginner &middot; 3/10</span> <code>POST /autogen/agent3</code></p>
    <div class="row"><b>AutoGen concepts</b><div class="pills"><span class="pill">UserProxyAgent (human in the loop)</span><span class="pill">RoundRobinGroupChat</span><span class="pill">Function tools</span><span class="pill">ListMemory</span><span class="pill">TextMentionTermination</span></div></div>
    <div class="io">
      <div><b>Expected input</b><p>A trip request stating the destination, duration, budget and interests. An optional line beginning with &#x27;Feedback:&#x27; requests one revision.</p></div>
      <div><b>Expected output</b><p>A day-by-day itinerary based on the live weather forecast, revised once if feedback is given and then approved.</p></div>
    </div>
    <div class="diagram"><svg class="fc" style="max-width:1219px;margin:0 auto" viewBox="0 0 1088 394" role="img" aria-label="flow diagram"><defs><marker id="ah3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5F7488"/></marker></defs><g class="fc-n" style="--i:0"><rect class="nb-dark" x="24" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="104.0" y="209.0" text-anchor="middle">Trip request</text></g><g class="fc-n" style="--i:1"><rect class="nb-brand" x="244" y="172" width="160" height="64" rx="13"/><text class="lb lb-brand" x="324.0" y="201.0" text-anchor="middle">Planner</text><text class="sb sb-brand" x="324.0" y="219.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:2"><rect class="nb-ghost" x="244" y="60" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="324.0" y="89.0" text-anchor="middle">get_weather</text><text class="sb sb-ghost" x="324.0" y="107.0" text-anchor="middle">plain Python function</text></g><g class="fc-n" style="--i:3"><rect class="nb-ghost" x="244" y="284" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="324.0" y="313.0" text-anchor="middle">Preferences</text><text class="sb sb-ghost" x="324.0" y="331.0" text-anchor="middle">ListMemory</text></g><g class="fc-n" style="--i:4"><rect class="nb-ghost" x="464" y="172" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="544.0" y="201.0" text-anchor="middle">You</text><text class="sb sb-ghost" x="544.0" y="219.0" text-anchor="middle">UserProxyAgent</text></g><g class="fc-n" style="--i:5"><rect class="nb-ghost" x="684" y="172" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="764.0" y="201.0" text-anchor="middle">APPROVE?</text><text class="sb sb-ghost" x="764.0" y="219.0" text-anchor="middle">TextMentionTermination</text></g><g class="fc-n" style="--i:6"><rect class="nb-dark" x="904" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="984.0" y="209.0" text-anchor="middle">Final itinerary</text></g><g class="fc-n" style="--i:7"><polyline class="fc-l" points="184.0,204.0 244.0,204.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="184.0,204.0 244.0,204.0"/><text class="el" x="214.0" y="197.0" text-anchor="middle">ask</text></g><g class="fc-n" style="--i:8"><polyline class="fc-l" points="300.0,172.0 300.0,124.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="300.0,172.0 300.0,124.0"/><text class="el" x="292.0" y="152.0" text-anchor="end">call</text></g><g class="fc-n" style="--i:9"><polyline class="fc-l" points="348.0,124.0 348.0,172.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="348.0,124.0 348.0,172.0"/><text class="el" x="356.0" y="152.0" text-anchor="start">forecast</text></g><g class="fc-n" style="--i:10"><polyline class="fc-l" points="324.0,284.0 324.0,236.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="324.0,284.0 324.0,236.0"/><text class="el" x="332.0" y="264.0" text-anchor="start">recall</text></g><g class="fc-n" style="--i:11"><polyline class="fc-l" points="404.0,190.0 464.0,190.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="404.0,190.0 464.0,190.0"/><text class="el" x="434.0" y="183.0" text-anchor="middle">plan</text></g><g class="fc-n" style="--i:12"><polyline class="fc-l" points="464.0,218.0 404.0,218.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="464.0,218.0 404.0,218.0"/><text class="el" x="434.0" y="235.0" text-anchor="middle">feedback</text></g><g class="fc-n" style="--i:13"><polyline class="fc-l" points="624.0,204.0 684.0,204.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="624.0,204.0 684.0,204.0"/><text class="el" x="654.0" y="197.0" text-anchor="middle">reply</text></g><g class="fc-n" style="--i:14"><polyline class="fc-l" points="844.0,204.0 904.0,204.0" marker-end="url(#ah3)" pathLength="1"/><polyline class="pulse" points="844.0,204.0 904.0,204.0"/><text class="el" x="874.0" y="197.0" text-anchor="middle">yes</text></g></svg></div>
    <label for="in3"><b>Input</b></label>
    <textarea id="in3" rows="3">3 days in Lisbon in March, mid budget, loves food</textarea>
    <div class="actions">
      <button type="button" data-agent="3">Run project 3</button>
      <span class="status" id="st3" role="status"></span>
    </div>
    <pre class="output" id="out3" hidden></pre>
  </section>
  <section class="card project fade" id="agent4">
    <h3><span class="step-num">4</span>Data Analyst with Code Execution</h3>
    <p class="meta"><span class="level">Intermediate &middot; 4/10</span> <code>POST /autogen/agent4</code></p>
    <div class="row"><b>AutoGen concepts</b><div class="pills"><span class="pill">CodeExecutorAgent</span><span class="pill">LocalCommandLineCodeExecutor</span><span class="pill">Code-writing AssistantAgent</span><span class="pill">Error-feedback loop</span><span class="pill">RoundRobinGroupChat</span></div></div>
    <div class="io">
      <div><b>Expected input</b><p>A question, followed by a line containing only &#x27;CSV:&#x27;, followed by the CSV data.</p></div>
      <div><b>Expected output</b><p>The figures computed by a Python script that was executed, with a short written summary.</p></div>
    </div>
    <div class="diagram"><svg class="fc" style="max-width:1219px;margin:0 auto" viewBox="0 0 1088 394" role="img" aria-label="flow diagram"><defs><marker id="ah4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5F7488"/></marker></defs><g class="fc-n" style="--i:0"><rect class="nb-dark" x="24" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="104.0" y="209.0" text-anchor="middle">Question + CSV</text></g><g class="fc-n" style="--i:1"><rect class="nb-brand" x="244" y="172" width="160" height="64" rx="13"/><text class="lb lb-brand" x="324.0" y="201.0" text-anchor="middle">Coder</text><text class="sb sb-brand" x="324.0" y="219.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:2"><rect class="nb-ghost" x="464" y="60" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="544.0" y="89.0" text-anchor="middle">csv + statistics</text><text class="sb sb-ghost" x="544.0" y="107.0" text-anchor="middle">Python standard library</text></g><g class="fc-n" style="--i:3"><rect class="nb-ghost" x="464" y="172" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="544.0" y="201.0" text-anchor="middle">Code Runner</text><text class="sb sb-ghost" x="544.0" y="219.0" text-anchor="middle">CodeExecutorAgent</text></g><g class="fc-n" style="--i:4"><rect class="nb-tint" x="684" y="172" width="160" height="64" rx="13"/><text class="lb lb-tint" x="764.0" y="201.0" text-anchor="middle">Analyst</text><text class="sb sb-tint" x="764.0" y="219.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:5"><rect class="nb-ghost" x="684" y="284" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="764.0" y="313.0" text-anchor="middle">DONE?</text><text class="sb sb-ghost" x="764.0" y="331.0" text-anchor="middle">TextMentionTermination</text></g><g class="fc-n" style="--i:6"><rect class="nb-dark" x="904" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="984.0" y="209.0" text-anchor="middle">Insights + chart</text></g><g class="fc-n" style="--i:7"><polyline class="fc-l" points="184.0,204.0 244.0,204.0" marker-end="url(#ah4)" pathLength="1"/><polyline class="pulse" points="184.0,204.0 244.0,204.0"/><text class="el" x="214.0" y="197.0" text-anchor="middle">ask</text></g><g class="fc-n" style="--i:8"><polyline class="fc-l" points="404.0,190.0 464.0,190.0" marker-end="url(#ah4)" pathLength="1"/><polyline class="pulse" points="404.0,190.0 464.0,190.0"/><text class="el" x="434.0" y="183.0" text-anchor="middle">code</text></g><g class="fc-n" style="--i:9"><polyline class="fc-l" points="464.0,218.0 404.0,218.0" marker-end="url(#ah4)" pathLength="1"/><polyline class="pulse" points="464.0,218.0 404.0,218.0"/><text class="el" x="434.0" y="235.0" text-anchor="middle">traceback</text></g><g class="fc-n" style="--i:10"><polyline class="fc-l" points="544.0,124.0 544.0,172.0" marker-end="url(#ah4)" pathLength="1"/><polyline class="pulse" points="544.0,124.0 544.0,172.0"/><text class="el" x="552.0" y="152.0" text-anchor="start">imports</text></g><g class="fc-n" style="--i:11"><polyline class="fc-l" points="624.0,204.0 684.0,204.0" marker-end="url(#ah4)" pathLength="1"/><polyline class="pulse" points="624.0,204.0 684.0,204.0"/><text class="el" x="654.0" y="197.0" text-anchor="middle">output</text></g><g class="fc-n" style="--i:12"><polyline class="fc-l" points="764.0,236.0 764.0,284.0" marker-end="url(#ah4)" pathLength="1"/><polyline class="pulse" points="764.0,236.0 764.0,284.0"/><text class="el" x="772.0" y="264.0" text-anchor="start">summary</text></g><g class="fc-n" style="--i:13"><polyline class="fc-l" points="844.0,204.0 904.0,204.0" marker-end="url(#ah4)" pathLength="1"/><polyline class="pulse" points="844.0,204.0 904.0,204.0"/><text class="el" x="874.0" y="197.0" text-anchor="middle">report</text></g></svg></div>
    <label for="in4"><b>Input</b></label>
    <textarea id="in4" rows="8">Which region earned the most?
CSV:
region,sales
North,120
South,250
East,180
West,90</textarea>
    <div class="actions">
      <button type="button" data-agent="4">Run project 4</button>
      <span class="status" id="st4" role="status"></span>
    </div>
    <pre class="output" id="out4" hidden></pre>
  </section>
  <section class="card project fade" id="agent5">
    <h3><span class="step-num">5</span>Customer Support Desk</h3>
    <p class="meta"><span class="level">Intermediate &middot; 5/10</span> <code>POST /autogen/agent5</code></p>
    <div class="row"><b>AutoGen concepts</b><div class="pills"><span class="pill">Swarm</span><span class="pill">Handoffs</span><span class="pill">HandoffTermination</span><span class="pill">Function tools</span><span class="pill">Human approval</span></div></div>
    <div class="io">
      <div><b>Expected input</b><p>A customer message about an order, a store policy or a refund. A pending refund is approved by sending &#x27;APPROVE REFUND&#x27; followed by the order number.</p></div>
      <div><b>Expected output</b><p>A reply from the appropriate specialist. Refunds are held until approved.</p></div>
    </div>
    <div class="diagram"><svg class="fc" style="max-width:1219px;margin:0 auto" viewBox="0 0 1088 394" role="img" aria-label="flow diagram"><defs><marker id="ah5" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5F7488"/></marker></defs><g class="fc-n" style="--i:0"><rect class="nb-dark" x="24" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="104.0" y="209.0" text-anchor="middle">Customer message</text></g><g class="fc-n" style="--i:1"><rect class="nb-brand" x="244" y="172" width="160" height="64" rx="13"/><text class="lb lb-brand" x="324.0" y="201.0" text-anchor="middle">Triage</text><text class="sb sb-brand" x="324.0" y="219.0" text-anchor="middle">Swarm entry agent</text></g><g class="fc-n" style="--i:2"><rect class="nb-tint" x="464" y="60" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="89.0" text-anchor="middle">Orders Agent</text><text class="sb sb-tint" x="544.0" y="107.0" text-anchor="middle">lookup_order tool</text></g><g class="fc-n" style="--i:3"><rect class="nb-tint" x="464" y="172" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="201.0" text-anchor="middle">FAQ Agent</text><text class="sb sb-tint" x="544.0" y="219.0" text-anchor="middle">memory lookup</text></g><g class="fc-n" style="--i:4"><rect class="nb-tint" x="464" y="284" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="313.0" text-anchor="middle">Refund Agent</text><text class="sb sb-tint" x="544.0" y="331.0" text-anchor="middle">issue_refund tool</text></g><g class="fc-n" style="--i:5"><rect class="nb-ghost" x="684" y="60" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="764.0" y="89.0" text-anchor="middle">orders</text><text class="sb sb-ghost" x="764.0" y="107.0" text-anchor="middle">Python dict</text></g><g class="fc-n" style="--i:6"><rect class="nb-ghost" x="684" y="172" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="764.0" y="201.0" text-anchor="middle">FAQ text</text><text class="sb sb-ghost" x="764.0" y="219.0" text-anchor="middle">ListMemory</text></g><g class="fc-n" style="--i:7"><rect class="nb-ghost" x="684" y="284" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="764.0" y="313.0" text-anchor="middle">You approve</text><text class="sb sb-ghost" x="764.0" y="331.0" text-anchor="middle">HandoffTermination</text></g><g class="fc-n" style="--i:8"><rect class="nb-dark" x="904" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="984.0" y="209.0" text-anchor="middle">Resolved</text></g><g class="fc-n" style="--i:9"><polyline class="fc-l" points="184.0,204.0 244.0,204.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="184.0,204.0 244.0,204.0"/><text class="el" x="214.0" y="197.0" text-anchor="middle">ticket</text></g><g class="fc-n" style="--i:10"><polyline class="fc-l" points="404.0,204.0 434.0,204.0 434.0,92.0 464.0,92.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 434.0,204.0 434.0,92.0 464.0,92.0"/></g><g class="fc-n" style="--i:11"><polyline class="fc-l" points="404.0,204.0 464.0,204.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 464.0,204.0"/></g><g class="fc-n" style="--i:12"><polyline class="fc-l" points="404.0,204.0 434.0,204.0 434.0,316.0 464.0,316.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 434.0,204.0 434.0,316.0 464.0,316.0"/></g><g class="fc-n" style="--i:13"><polyline class="fc-l" points="624.0,92.0 684.0,92.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="624.0,92.0 684.0,92.0"/><text class="el" x="654.0" y="85.0" text-anchor="middle">query</text></g><g class="fc-n" style="--i:14"><polyline class="fc-l" points="624.0,204.0 684.0,204.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="624.0,204.0 684.0,204.0"/><text class="el" x="654.0" y="197.0" text-anchor="middle">recall</text></g><g class="fc-n" style="--i:15"><polyline class="fc-l" points="624.0,316.0 684.0,316.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="624.0,316.0 684.0,316.0"/><text class="el" x="654.0" y="309.0" text-anchor="middle">handoff</text></g><g class="fc-n" style="--i:16"><polyline class="fc-l" points="844.0,92.0 984.0,92.0 984.0,172.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="844.0,92.0 984.0,92.0 984.0,172.0"/><text class="el" x="914.0" y="85.0" text-anchor="middle">answer</text></g><g class="fc-n" style="--i:17"><polyline class="fc-l" points="844.0,204.0 904.0,204.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="844.0,204.0 904.0,204.0"/><text class="el" x="874.0" y="197.0" text-anchor="middle">answer</text></g><g class="fc-n" style="--i:18"><polyline class="fc-l" points="844.0,316.0 984.0,316.0 984.0,236.0" marker-end="url(#ah5)" pathLength="1"/><polyline class="pulse" points="844.0,316.0 984.0,316.0 984.0,236.0"/><text class="el" x="914.0" y="309.0" text-anchor="middle">approved</text></g></svg></div>
    <label for="in5"><b>Input</b></label>
    <textarea id="in5" rows="3">Where is order A-1042?</textarea>
    <div class="actions">
      <button type="button" data-agent="5">Run project 5</button>
      <span class="status" id="st5" role="status"></span>
    </div>
    <pre class="output" id="out5" hidden></pre>
  </section>
  <section class="card project fade" id="agent7">
    <h3><span class="step-num">7</span>Content Studio</h3>
    <p class="meta"><span class="level">Advanced &middot; 7/10</span> <code>POST /autogen/agent7</code></p>
    <div class="row"><b>AutoGen concepts</b><div class="pills"><span class="pill">GraphFlow and DiGraphBuilder</span><span class="pill">Parallel fan-out and fan-in</span><span class="pill">Conditional edges</span><span class="pill">MessageFilterAgent</span><span class="pill">ListMemory</span><span class="pill">UserProxyAgent</span></div></div>
    <div class="io">
      <div><b>Expected input</b><p>A campaign brief stating the product, the audience and the tone of voice. An optional line beginning with &#x27;Feedback:&#x27; requests one revision.</p></div>
      <div><b>Expected output</b><p>A content pack containing blog copy, an SEO title with keywords, and social media posts.</p></div>
    </div>
    <div class="diagram"><svg class="fc" style="max-width:1219px;margin:0 auto" viewBox="0 0 1088 394" role="img" aria-label="flow diagram"><defs><marker id="ah7" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5F7488"/></marker></defs><g class="fc-n" style="--i:0"><rect class="nb-dark" x="24" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="104.0" y="209.0" text-anchor="middle">Campaign brief</text></g><g class="fc-n" style="--i:1"><rect class="nb-brand" x="244" y="172" width="160" height="64" rx="13"/><text class="lb lb-brand" x="324.0" y="201.0" text-anchor="middle">Researcher</text><text class="sb sb-brand" x="324.0" y="219.0" text-anchor="middle">tool: web_search</text></g><g class="fc-n" style="--i:2"><rect class="nb-ghost" x="244" y="60" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="324.0" y="89.0" text-anchor="middle">Brand voice</text><text class="sb sb-ghost" x="324.0" y="107.0" text-anchor="middle">ListMemory</text></g><g class="fc-n" style="--i:3"><rect class="nb-ghost" x="244" y="284" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="324.0" y="313.0" text-anchor="middle">web_search</text><text class="sb sb-ghost" x="324.0" y="331.0" text-anchor="middle">DuckDuckGo · free</text></g><g class="fc-n" style="--i:4"><rect class="nb-tint" x="464" y="60" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="89.0" text-anchor="middle">Copywriter</text><text class="sb sb-tint" x="544.0" y="107.0" text-anchor="middle">MessageFilterAgent</text></g><g class="fc-n" style="--i:5"><rect class="nb-tint" x="464" y="172" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="201.0" text-anchor="middle">SEO Strategist</text><text class="sb sb-tint" x="544.0" y="219.0" text-anchor="middle">MessageFilterAgent</text></g><g class="fc-n" style="--i:6"><rect class="nb-tint" x="464" y="284" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="313.0" text-anchor="middle">Social Writer</text><text class="sb sb-tint" x="544.0" y="331.0" text-anchor="middle">MessageFilterAgent</text></g><g class="fc-n" style="--i:7"><rect class="nb-tint" x="684" y="172" width="160" height="64" rx="13"/><text class="lb lb-tint" x="764.0" y="201.0" text-anchor="middle">Editor</text><text class="sb sb-tint" x="764.0" y="219.0" text-anchor="middle">fan-in: waits for all</text></g><g class="fc-n" style="--i:8"><rect class="nb-ghost" x="904" y="172" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="984.0" y="201.0" text-anchor="middle">You approve</text><text class="sb sb-ghost" x="984.0" y="219.0" text-anchor="middle">UserProxyAgent</text></g><g class="fc-n" style="--i:9"><rect class="nb-dark" x="904" y="284" width="160" height="64" rx="13"/><text class="lb lb-dark" x="984.0" y="321.0" text-anchor="middle">Content pack</text></g><g class="fc-n" style="--i:10"><polyline class="fc-l" points="184.0,204.0 244.0,204.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="184.0,204.0 244.0,204.0"/><text class="el" x="214.0" y="197.0" text-anchor="middle">brief</text></g><g class="fc-n" style="--i:11"><polyline class="fc-l" points="300.0,124.0 300.0,172.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="300.0,124.0 300.0,172.0"/><text class="el" x="292.0" y="152.0" text-anchor="end">tone</text></g><g class="fc-n" style="--i:12"><polyline class="fc-l" points="300.0,236.0 300.0,284.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="300.0,236.0 300.0,284.0"/><text class="el" x="292.0" y="264.0" text-anchor="end">call</text></g><g class="fc-n" style="--i:13"><polyline class="fc-l" points="348.0,284.0 348.0,236.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="348.0,284.0 348.0,236.0"/><text class="el" x="356.0" y="264.0" text-anchor="start">facts</text></g><g class="fc-n" style="--i:14"><polyline class="fc-l" points="404.0,204.0 434.0,204.0 434.0,92.0 464.0,92.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 434.0,204.0 434.0,92.0 464.0,92.0"/></g><g class="fc-n" style="--i:15"><polyline class="fc-l" points="404.0,204.0 464.0,204.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 464.0,204.0"/></g><g class="fc-n" style="--i:16"><polyline class="fc-l" points="404.0,204.0 434.0,204.0 434.0,316.0 464.0,316.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 434.0,204.0 434.0,316.0 464.0,316.0"/></g><g class="fc-n" style="--i:17"><polyline class="fc-l" points="624.0,92.0 654.0,92.0 654.0,204.0 684.0,204.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="624.0,92.0 654.0,92.0 654.0,204.0 684.0,204.0"/></g><g class="fc-n" style="--i:18"><polyline class="fc-l" points="624.0,204.0 684.0,204.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="624.0,204.0 684.0,204.0"/></g><g class="fc-n" style="--i:19"><polyline class="fc-l" points="624.0,316.0 654.0,316.0 654.0,204.0 684.0,204.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="624.0,316.0 654.0,316.0 654.0,204.0 684.0,204.0"/></g><g class="fc-n" style="--i:20"><polyline class="fc-l" points="844.0,190.0 904.0,190.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="844.0,190.0 904.0,190.0"/><text class="el" x="874.0" y="183.0" text-anchor="middle">review</text></g><g class="fc-n" style="--i:21"><polyline class="fc-l" points="904.0,218.0 844.0,218.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="904.0,218.0 844.0,218.0"/><text class="el" x="874.0" y="235.0" text-anchor="middle">revise</text></g><g class="fc-n" style="--i:22"><polyline class="fc-l" points="794.0,172.0 794.0,146.0 354.0,146.0 354.0,172.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="794.0,172.0 794.0,146.0 354.0,146.0 354.0,172.0"/><text class="el" x="574.0" y="139.0" text-anchor="middle">condition: facts missing</text></g><g class="fc-n" style="--i:23"><polyline class="fc-l" points="984.0,236.0 984.0,284.0" marker-end="url(#ah7)" pathLength="1"/><polyline class="pulse" points="984.0,236.0 984.0,284.0"/><text class="el" x="992.0" y="264.0" text-anchor="start">approve</text></g></svg></div>
    <label for="in7"><b>Input</b></label>
    <textarea id="in7" rows="3">Product: a reusable insulated water bottle. Audience: university students. Tone: practical and friendly.</textarea>
    <div class="actions">
      <button type="button" data-agent="7">Run project 7</button>
      <span class="status" id="st7" role="status"></span>
    </div>
    <pre class="output" id="out7" hidden></pre>
  </section>
  <section class="card project fade" id="agent9">
    <h3><span class="step-num">9</span>Feature Factory</h3>
    <p class="meta"><span class="level">Expert &middot; 9/10</span> <code>POST /autogen/agent9</code></p>
    <div class="row"><b>AutoGen concepts</b><div class="pills"><span class="pill">GraphFlow with conditional edges</span><span class="pill">Loops in a graph</span><span class="pill">CodeExecutorAgent</span><span class="pill">save_state</span><span class="pill">Function tools</span><span class="pill">UserProxyAgent</span></div></div>
    <div class="io">
      <div><b>Expected input</b><p>A feature request in plain English.</p></div>
      <div><b>Expected output</b><p>Tested and reviewed Python code with its tests and documentation, and the location of the saved team state.</p></div>
    </div>
    <div class="diagram"><svg class="fc" style="max-width:1465px;margin:0 auto" viewBox="0 0 1308 394" role="img" aria-label="flow diagram"><defs><marker id="ah9" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5F7488"/></marker></defs><g class="fc-n" style="--i:0"><rect class="nb-dark" x="24" y="172" width="160" height="64" rx="13"/><text class="lb lb-dark" x="104.0" y="209.0" text-anchor="middle">Feature request</text></g><g class="fc-n" style="--i:1"><rect class="nb-brand" x="244" y="172" width="160" height="64" rx="13"/><text class="lb lb-brand" x="324.0" y="201.0" text-anchor="middle">Planner</text><text class="sb sb-brand" x="324.0" y="219.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:2"><rect class="nb-tint" x="464" y="60" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="89.0" text-anchor="middle">Test Writer</text><text class="sb sb-tint" x="544.0" y="107.0" text-anchor="middle">writes asserts first</text></g><g class="fc-n" style="--i:3"><rect class="nb-tint" x="464" y="172" width="160" height="64" rx="13"/><text class="lb lb-tint" x="544.0" y="201.0" text-anchor="middle">Coder</text><text class="sb sb-tint" x="544.0" y="219.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:4"><rect class="nb-ghost" x="684" y="172" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="764.0" y="201.0" text-anchor="middle">Test Runner</text><text class="sb sb-ghost" x="764.0" y="219.0" text-anchor="middle">plain asserts · local</text></g><g class="fc-n" style="--i:5"><rect class="nb-tint" x="904" y="172" width="160" height="64" rx="13"/><text class="lb lb-tint" x="984.0" y="201.0" text-anchor="middle">Security Reviewer</text><text class="sb sb-tint" x="984.0" y="219.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:6"><rect class="nb-tint" x="1124" y="172" width="160" height="64" rx="13"/><text class="lb lb-tint" x="1204.0" y="201.0" text-anchor="middle">Reviewer</text><text class="sb sb-tint" x="1204.0" y="219.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:7"><rect class="nb-ghost" x="244" y="284" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="324.0" y="313.0" text-anchor="middle">State store</text><text class="sb sb-ghost" x="324.0" y="331.0" text-anchor="middle">save_state / load_state</text></g><g class="fc-n" style="--i:8"><rect class="nb-tint" x="1124" y="284" width="160" height="64" rx="13"/><text class="lb lb-tint" x="1204.0" y="313.0" text-anchor="middle">Doc Writer</text><text class="sb sb-tint" x="1204.0" y="331.0" text-anchor="middle">AssistantAgent</text></g><g class="fc-n" style="--i:9"><rect class="nb-ghost" x="904" y="284" width="160" height="64" rx="13"/><text class="lb lb-ghost" x="984.0" y="313.0" text-anchor="middle">You: final OK</text><text class="sb sb-ghost" x="984.0" y="331.0" text-anchor="middle">UserProxyAgent</text></g><g class="fc-n" style="--i:10"><rect class="nb-dark" x="684" y="284" width="160" height="64" rx="13"/><text class="lb lb-dark" x="764.0" y="321.0" text-anchor="middle">Merged PR</text></g><g class="fc-n" style="--i:11"><polyline class="fc-l" points="184.0,204.0 244.0,204.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="184.0,204.0 244.0,204.0"/><text class="el" x="214.0" y="197.0" text-anchor="middle">spec</text></g><g class="fc-n" style="--i:12"><polyline class="fc-l" points="404.0,204.0 434.0,204.0 434.0,92.0 464.0,92.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 434.0,204.0 434.0,92.0 464.0,92.0"/></g><g class="fc-n" style="--i:13"><polyline class="fc-l" points="544.0,124.0 544.0,172.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="544.0,124.0 544.0,172.0"/><text class="el" x="536.0" y="152.0" text-anchor="end">tests</text></g><g class="fc-n" style="--i:14"><polyline class="fc-l" points="404.0,204.0 464.0,204.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="404.0,204.0 464.0,204.0"/><text class="el" x="434.0" y="197.0" text-anchor="middle">plan</text></g><g class="fc-n" style="--i:15"><polyline class="fc-l" points="624.0,190.0 684.0,190.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="624.0,190.0 684.0,190.0"/><text class="el" x="654.0" y="183.0" text-anchor="middle">code</text></g><g class="fc-n" style="--i:16"><polyline class="fc-l" points="684.0,218.0 624.0,218.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="684.0,218.0 624.0,218.0"/><text class="el" x="654.0" y="235.0" text-anchor="middle">if fail</text></g><g class="fc-n" style="--i:17"><polyline class="fc-l" points="844.0,204.0 904.0,204.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="844.0,204.0 904.0,204.0"/><text class="el" x="874.0" y="197.0" text-anchor="middle">if pass</text></g><g class="fc-n" style="--i:18"><polyline class="fc-l" points="984.0,236.0 984.0,262.0 544.0,262.0 544.0,236.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="984.0,236.0 984.0,262.0 544.0,262.0 544.0,236.0"/><text class="el" x="764.0" y="255.0" text-anchor="middle">if vulnerable</text></g><g class="fc-n" style="--i:19"><polyline class="fc-l" points="1064.0,204.0 1124.0,204.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="1064.0,204.0 1124.0,204.0"/><text class="el" x="1094.0" y="197.0" text-anchor="middle">clean</text></g><g class="fc-n" style="--i:20"><polyline class="fc-l" points="1234.0,172.0 1234.0,146.0 574.0,146.0 574.0,172.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="1234.0,172.0 1234.0,146.0 574.0,146.0 574.0,172.0"/><text class="el" x="904.0" y="139.0" text-anchor="middle">if changes needed</text></g><g class="fc-n" style="--i:21"><polyline class="fc-l" points="1204.0,236.0 1204.0,284.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="1204.0,236.0 1204.0,284.0"/><text class="el" x="1212.0" y="264.0" text-anchor="start">if approved</text></g><g class="fc-n" style="--i:22"><polyline class="fc-l" points="1124.0,316.0 1064.0,316.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="1124.0,316.0 1064.0,316.0"/><text class="el" x="1094.0" y="309.0" text-anchor="middle">docs</text></g><g class="fc-n" style="--i:23"><polyline class="fc-l" points="904.0,316.0 844.0,316.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="904.0,316.0 844.0,316.0"/><text class="el" x="874.0" y="309.0" text-anchor="middle">merge</text></g><g class="fc-n" style="--i:24"><polyline class="fc-l" points="324.0,284.0 324.0,236.0" marker-end="url(#ah9)" pathLength="1"/><polyline class="pulse" points="324.0,284.0 324.0,236.0"/><text class="el" x="332.0" y="264.0" text-anchor="start">load_state</text></g></svg></div>
    <label for="in9"><b>Input</b></label>
    <textarea id="in9" rows="3">Add a function that validates email addresses.</textarea>
    <div class="actions">
      <button type="button" data-agent="9">Run project 9</button>
      <span class="status" id="st9" role="status"></span>
    </div>
    <pre class="output" id="out9" hidden></pre>
  </section>
</main>

<script>
  const items = document.querySelectorAll('.fade');
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); }
    });
  }, { threshold: 0.08 });
  items.forEach((el) => io.observe(el));

  async function runAgent(button) {
    const n = button.dataset.agent;
    const input = document.getElementById('in' + n).value;
    const status = document.getElementById('st' + n);
    const out = document.getElementById('out' + n);
    if (!input.trim()) {
      status.className = 'status error';
      status.textContent = 'Please enter an input before running the project.';
      return;
    }
    button.disabled = true;
    status.className = 'status';
    status.innerHTML = '<span class="spinner"></span>Running. This may take up to 90 seconds.';
    out.hidden = true;
    out.className = 'output';
    const started = Date.now();
    try {
      const res = await fetch('autogen/agent' + n, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: input })
      });
      let data = null;
      try { data = await res.json(); } catch (err) { data = null; }
      const text = data && typeof data.output === 'string' ? data.output : 'The server returned an unexpected response (HTTP ' + res.status + ').';
      out.textContent = text;
      out.hidden = false;
      const secs = ((Date.now() - started) / 1000).toFixed(1);
      if (res.ok) {
        status.textContent = 'Completed in ' + secs + ' seconds.';
      } else {
        out.classList.add('error');
        status.className = 'status error';
        status.textContent = 'The request failed (HTTP ' + res.status + ').';
      }
    } catch (err) {
      out.textContent = 'The server could not be reached. Please check the connection and try again.';
      out.classList.add('error');
      out.hidden = false;
      status.className = 'status error';
      status.textContent = 'Network error.';
    } finally {
      button.disabled = false;
    }
  }
  document.querySelectorAll('button[data-agent]').forEach((b) => b.addEventListener('click', () => runAgent(b)));
</script>
</body>
</html>
"""


# ---------- app ----------
app = FastAPI(
    title="AutoGen Multi-Agent Projects Backend",
    description="Five AutoGen multi-agent projects served over POST /autogen/agentN.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AgentRequest(BaseModel):
    input: str = Field(max_length=MAX_INPUT_CHARS)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    # Keep the {"output": ...} shape even for malformed requests.
    return JSONResponse(
        status_code=422,
        content={"output": f'Please send JSON in the form {{"input": "your text"}} (text only, up to {MAX_INPUT_CHARS:,} characters).'},
    )


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log_error("unexpected", exc)
    return JSONResponse(status_code=500, content={"output": "An unexpected error occurred. Please try again."})


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return HTMLResponse(DASHBOARD_HTML)


@app.get("/health")
async def health():
    return {"status": "ok", "model": GEMINI_MODEL}


def _needs_model(text: str) -> bool:
    """Blank input is answered without a model call, so it should not wait in the queue."""
    return bool(text.strip())


@app.post("/autogen/agent3")
async def agent3(req: AgentRequest):
    return await run_team(lambda: run_agent3(req.input), use_lock=_needs_model(req.input))


@app.post("/autogen/agent4")
async def agent4(req: AgentRequest):
    return await run_team(lambda: run_agent4(req.input), use_lock=_needs_model(req.input))


@app.post("/autogen/agent5")
async def agent5(req: AgentRequest):
    # "APPROVE REFUND <id>" is handled in plain Python (no model call), so it skips the queue.
    is_approval = bool(re.match(r"\s*APPROVE\s+REFUND\b", req.input, re.IGNORECASE))
    return await run_team(lambda: run_agent5(req.input), use_lock=_needs_model(req.input) and not is_approval)


@app.post("/autogen/agent7")
async def agent7(req: AgentRequest):
    return await run_team(lambda: run_agent7(req.input), use_lock=_needs_model(req.input))


@app.post("/autogen/agent9")
async def agent9(req: AgentRequest):
    return await run_team(lambda: run_agent9(req.input), use_lock=_needs_model(req.input))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
