"""
NeMo Guardrails tool-result rail for the agent's search tools.

Every item a tool is about to return (one policy excerpt, or one court case) is checked by the
"tool safety check tool result" rail in tool_guardrails/config.yml. Flagged items are
dropped and logged; the rest are returned. Checking items one by one means a single bad excerpt
can't take the whole answer down, and the LLM never sees it.

Fail closed: if the check itself errors (API down, timeout), the item is dropped too, because an
unchecked result is exactly what this rail exists to stop.
"""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from nemoguardrails import RailsConfig
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.rails.llm.options import RailStatus, RailType

load_dotenv(Path(__file__).parent / ".env")  # the judge needs OPENAI_API_KEY
logging.getLogger("nemoguardrails").setLevel(logging.ERROR)  # IORails logs every check at INFO
log = logging.getLogger("tool_guard")
CONFIG = RailsConfig.from_path(str(Path(__file__).parent / "tool_guardrails"))


def _messages(tool_name: str, arguments: dict, content: str) -> list[dict]:
    """A tool call and its result, in the Chat Completions format the rail reads."""
    return [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": tool_name, "arguments": json.dumps(arguments)},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": content},
    ]


async def _check_all(tool_name: str, arguments: dict, items: list[str]) -> list[tuple[bool, str]]:
    async with IORails(CONFIG, _report_usage=False) as engine:
        async def check(item):
            try:
                result = await engine.check_async(_messages(tool_name, arguments, item),
                                                  rail_types=[RailType.TOOL_RESULT])
            except Exception as error:  # fail closed
                return False, f"check failed: {type(error).__name__}"
            return result.status != RailStatus.BLOCKED, result.reason or ""
        return await asyncio.gather(*(check(item) for item in items))


def filter_tool_results(tool_name: str, arguments: dict, items: list[str]) -> tuple[list[str], list[str]]:
    """Return (allowed items, reasons for each blocked item)."""
    if not items:
        return [], []
    # Run in a fresh thread with its own event loop: the tool may be called from inside
    # the outer guardrails' running loop, where asyncio.run() isn't allowed.
    with ThreadPoolExecutor(max_workers=1) as pool:
        verdicts = pool.submit(asyncio.run, _check_all(tool_name, arguments, items)).result()
    allowed = [item for item, (ok, _) in zip(items, verdicts) if ok]
    blocked = [reason for ok, reason in verdicts if not ok]
    for reason in blocked:
        log.warning("tool result blocked (%s): %s", tool_name, reason)
    return allowed, blocked
