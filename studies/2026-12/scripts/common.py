"""Shared loading, sampling and statistics for the December 2026 studies.

Fetch the two corpora first:

    kb-arena datasets --name wixqa --destination datasets/wixqa
    kb-arena datasets --name techqa --destination datasets/techqa
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from kb_arena.benchmark.questions import load_questions
from kb_arena.settings import settings

SEED = 20261222
RESULTS = Path(
    os.environ.get("KB_STUDY_RESULTS", Path(__file__).resolve().parent.parent / "results")
)
WORK = Path(os.environ.get("KB_STUDY_WORK", "/tmp/kb-study")).resolve()
CORPORA = ("wixqa", "techqa")
AGENT_MODEL = "claude-haiku-5-5"
WRITER_MODEL = "claude-sonnet-5-6"
REPEATS = (1, 2, 3)
PORTS = {"wixqa": 8771, "techqa": 8772}
WHAT = {
    "wixqa": "help-center articles of Wix, a website builder",
    "techqa": "IBM technical support documents",
}


def load_docs(corpus: str) -> list[dict]:
    """Every document as {id, title, text}. The id is the file name without .md."""
    docs = []
    for path in sorted((Path(settings.datasets_path) / corpus / "raw").glob("*.md")):
        title, _, text = path.read_text(encoding="utf-8").partition("\n")
        docs.append({"id": path.stem, "title": title.removeprefix("# ").strip(), "text": text})
    return docs


def real_questions(corpus: str) -> dict[str, dict]:
    return {
        q.id: {
            "id": q.id,
            "question": q.question,
            "answer": q.ground_truth.answer,
            "needed": [ref.split("::")[0] for ref in q.ground_truth.source_refs],
        }
        for q in load_questions(corpus)
    }


def study_sample(corpus: str) -> list[dict]:
    """The 200 questions of Study 1. The Wix tickets skip the 100 that the pilot used."""
    questions = real_questions(corpus)
    rng = random.Random(SEED)
    if corpus == "wixqa":
        tickets = sorted(i for i in questions if i.startswith("wixqa-expert-"))
        chats = sorted(i for i in questions if i.startswith("wixqa-chat-"))
        order = rng.sample(range(len(tickets)), len(tickets))
        picked = [tickets[i] for i in order[100:200]] + rng.sample(chats, 100)
    else:
        picked = rng.sample(sorted(questions), 200)
    return [questions[i] for i in picked]


def recall_at_5(needed: list[str], found: list[str]) -> float:
    """KB Arena writes document ids in lower case, and IBM's file names have capitals."""
    want, got = ({i.lower() for i in ids} for ids in (needed, found[:5]))
    return len(want & got) / len(want)


def paired_gap(a, b, draws: int = 10_000) -> dict:
    """Mean of a minus b over the same questions, its 95% range, and the gap 80% power can see."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "gap": round(float(d.mean()), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
        "detectable": round(float(2.8 * d.std(ddof=1) / len(d) ** 0.5), 4),
        "questions": len(d),
    }


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def save_rows(path: Path, rows: list[dict]) -> None:
    """Replace the checkpoint only after the full next batch is on disk."""
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with staged.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        staged.replace(path)


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def study_id(corpus: str, docs: list[dict] | None = None) -> str:
    """Cover the texts, question labels, prompts and index configuration."""
    scripts = Path(__file__).parent
    sources = {path.name: path.read_text() for path in sorted(scripts.glob("*.py"))}
    return digest(
        [corpus, load_docs(corpus) if docs is None else docs, real_questions(corpus), sources]
    )


def check_run(rows: list[dict], identity: str) -> None:
    if any(row.get("study_id") != identity for row in rows):
        raise ValueError("Study inputs changed or lack provenance. Use a fresh results directory.")
    runtimes = {(r.get("resolved_model"), r.get("cli_version")) for r in rows}
    if len(runtimes) > 1 or any(not model or not version for model, version in runtimes):
        raise ValueError("Missing or inconsistent model and CLI versions in study results")


def unique_rows(rows: list[dict], *fields: str) -> dict[tuple, dict]:
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in indexed:
            raise ValueError(f"Duplicate result for {key}")
        indexed[key] = row
    return indexed


def numbered_output(output: dict, field: str, item_key: str, count: int) -> dict:
    items = output.get(field)
    if not isinstance(items, list) or len(items) != count:
        raise StudyInterruptedError(f"Expected {count} items in {field}")
    keys = [item.get(item_key) if isinstance(item, dict) else None for item in items]
    if any(type(i) is not int for i in keys) or set(keys) != set(range(count)):
        raise StudyInterruptedError(f"Invalid or duplicate item numbers in {field}")
    return dict(zip(keys, items, strict=True))


class StudyInterruptedError(RuntimeError):
    """An infrastructure failure leaves this item eligible for a retry."""


@contextmanager
def exclusive_run():
    with ExitStack() as stack:
        for folder in sorted({WORK.resolve(), RESULTS.resolve()}):
            folder.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((folder / "study.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise StudyInterruptedError("Another study command is already running") from exc
        yield


def native(runtime: str, args: list[str], **kwargs) -> subprocess.CompletedProcess:
    launcher = os.environ.get("KB_STUDY_LAUNCHER")
    if not launcher or not Path(launcher).is_absolute() or not Path(launcher).is_file():
        raise StudyInterruptedError(
            "Set KB_STUDY_LAUNCHER to the absolute subscription-cli.py path"
        )
    try:
        result = subprocess.run(
            [sys.executable, launcher, runtime, "--", *args],
            capture_output=True,
            text=True,
            **kwargs,
        )
    except OSError as exc:
        raise StudyInterruptedError(f"{runtime} could not start") from exc
    if result.returncode:
        raise StudyInterruptedError(
            f"{runtime} exited with code {result.returncode}. "
            "Check subscription and runtime status."
        )
    return result


def verify_started_timeout(exc: subprocess.TimeoutExpired, model: str) -> dict:
    """A launcher deadline without a model init leaves the item pending."""
    output = exc.stdout or b""
    if isinstance(output, bytes):
        output = output.decode(errors="replace")
    runtime = None
    responded = False
    calls = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") in {"result", "error"} or event.get("api_error_status"):
            raise StudyInterruptedError(
                "Launcher timed out after a provider result or error"
            ) from exc
        if event.get("type") == "assistant" and not event.get("error"):
            responded = True
            for block in event["message"]["content"]:
                if block.get("type") == "tool_use":
                    calls.append({"tool": block["name"], "input": json.dumps(block["input"])})
        resolved = event.get("model")
        if (
            event.get("type") == "system"
            and event.get("subtype") == "init"
            and isinstance(resolved, str)
            and (resolved == model or resolved.startswith(model + "-"))
            and event.get("claude_code_version")
        ):
            runtime = {"resolved_model": resolved, "cli_version": event["claude_code_version"]}
    if runtime and responded:
        return {**runtime, "calls": calls}
    raise StudyInterruptedError("Claude Code timed out before reporting model startup") from exc


def claude(
    prompt: str,
    *args: str,
    cwd: Path,
    model: str,
    timeout: int = 900,
    search_receipt: Path | None = None,
) -> dict:
    """One Claude Code session with no user settings, plugins, memory or API key.

    Returns the final result event, plus the tool calls it made.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
    env.pop("KB_STUDY_SEARCH_RECEIPT", None)
    if search_receipt is not None:
        env["KB_STUDY_SEARCH_RECEIPT"] = str(search_receipt)
    # Grep stops after 20 seconds by default. On a slow disk that fails a search over 28,481
    # files, and the session then looks like a search that found nothing.
    env["CLAUDE_CODE_GLOB_TIMEOUT_SECONDS"] = "120"
    command = [
        "-p", "--model", model, "--effort", "medium", "--setting-sources", "",
        "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
        "--output-format", "stream-json", "--verbose", *args,
    ]  # fmt: skip
    done = native("claude", command, input=prompt, cwd=cwd, env=env, timeout=timeout)
    result, init, calls, timeouts = {}, {}, [], 0
    for line in done.stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError as exc:
            raise StudyInterruptedError("Claude Code returned unreadable output") from exc
        if event.get("type") == "system" and event.get("subtype") == "init":
            init = event
        elif event.get("type") == "user":
            for block in event.get("message", {}).get("content", []):
                if isinstance(block, dict) and block.get("is_error"):
                    message = str(block.get("content", ""))
                    if "permission denied" in message.lower():
                        raise StudyInterruptedError("The tool could not read the study documents")
                    timeouts += int("search timed out" in message or "Command timed out" in message)
        elif event.get("type") == "assistant":
            calls += [
                {"tool": b["name"], "input": json.dumps(b["input"])}
                for b in event["message"]["content"]
                if b.get("type") == "tool_use"
            ]
        elif event.get("type") == "result":
            result = event
    if (
        result.get("subtype") != "success"
        or result.get("is_error")
        or result.get("api_error_status")
    ):
        raise StudyInterruptedError("Claude Code did not finish the item successfully")
    resolved = init.get("model")
    if not isinstance(resolved, str) or (
        resolved != model and not resolved.startswith(model + "-")
    ):
        raise StudyInterruptedError(
            "Claude Code reported a different model from the requested model"
        )
    output = result.get("structured_output")
    if not isinstance(output, dict):
        raise StudyInterruptedError("Claude Code returned no structured result")
    usage = result.get("usage") or {}
    return {
        "output": output,
        "ended": result.get("subtype"),
        "resolved_model": resolved,
        "cli_version": init.get("claude_code_version"),
        "calls": calls,
        "search_timeouts": timeouts,
        "tokens_in": sum(
            usage.get(k) or 0
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        ),
        "tokens_out": usage.get("output_tokens") or 0,
        "list_price_usd": result.get("total_cost_usd"),
    }
