"""Ask Claude Code each study question, with its file tools, with an index, or with no documents.

    python run_agents.py wixqa files --repeat 1
    python run_agents.py wixqa index --repeat 1    # needs `search_index.py serve wixqa`
    python run_agents.py wixqa memory --repeat 1

A finished question is skipped, so a stopped run continues where it left off.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path, PurePath

from common import (
    AGENT_MODEL,
    PORTS,
    REPEATS,
    RESULTS,
    WHAT,
    WORK,
    StudyInterruptedError,
    check_run,
    claude,
    exclusive_run,
    read_rows,
    recall_at_5,
    save_rows,
    study_id,
    study_sample,
    unique_rows,
    verify_started_timeout,
)

from kb_arena.settings import settings

HOW = {
    "files": "Search the files with your own tools.",
    "files-titles": "Search the files with your own tools.",
    "index": 'Run ./search "your query" to query a search index over the documents. '
    "You can run it more than once, and you can read any file.",
}
TOOLS = {
    "files": ("--tools", "Grep,Glob,Read", "--allowedTools", "Grep,Glob,Read"),
    "files-titles": ("--tools", "Grep,Glob,Read", "--allowedTools", "Grep,Glob,Read"),
    "index": ("--tools", "Bash,Read", "--allowedTools", "Bash(./search:*),Read"),
    "memory": ("--tools", ""),
}
PROMPT = (
    "The docs/ folder holds {count:,} {what}, one per file. {how} A customer asks:\n\n"
    "<question>\n{question}\n</question>\n\n"
    "Find the documents that a support agent needs to answer this. Return up to 5 file names, "
    "the most useful first, and a short answer based only on those documents."
)
MEMORY_PROMPT = (
    "You answer support questions. The product documents are {what}, and you cannot open them. "
    "A customer asks:\n\n<question>\n{question}\n</question>\n\n"
    "Give a short answer from what you know. If you do not know, say so."
)


def schema(with_files: bool) -> str:
    fields = {"answer": {"type": "string"}}
    if with_files:
        fields["files"] = {"type": "array", "items": {"type": "string"}, "maxItems": 5}
    return json.dumps({"type": "object", "properties": fields, "required": list(fields)})


def exam_folder(corpus: str, arm: str, identity: str) -> tuple[Path, dict[str, str]]:
    """Copy only documents. The runner checks reported file paths after each session."""
    folder = WORK / "exam" / corpus / arm
    raw = Path(settings.datasets_path) / corpus / "raw"
    if arm == "memory":
        folder.mkdir(parents=True, exist_ok=True)
        return folder, {}
    paths = sorted(raw.glob("*.md"))
    if not paths:
        raise StudyInterruptedError(f"No documents found for {corpus}")
    names = {title_filename(path) if arm == "files-titles" else path.name: path for path in paths}
    folder.mkdir(parents=True, exist_ok=True)
    docs = folder / "docs"
    if not docs.exists():
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            staged = Path(tmp) / "docs"
            staged.mkdir()
            for name, path in names.items():
                shutil.copyfile(path, staged / name)
            staged.rename(docs)
    if (
        docs.is_symlink()
        or {p.name for p in docs.iterdir()} != names.keys()
        or any(
            (docs / name).is_symlink() or (docs / name).read_bytes() != path.read_bytes()
            for name, path in names.items()
        )
    ):
        raise StudyInterruptedError(
            "Exam documents differ from the source. Use a fresh work directory."
        )
    if arm == "index":
        script = folder / "search"
        url = f"http://127.0.0.1:{PORTS[corpus]}/search/{identity}"
        script.write_text(
            "#!/bin/sh\n"
            "receipt=${KB_STUDY_SEARCH_RECEIPT:-}\n"
            'if [ -n "$receipt" ]; then printf "start\\n" >> "$receipt" || exit 1; fi\n'
            f'printf "%s" "$*" | curl -sf -m 60 --data-binary @- {url}\n'
            "rc=$?\n"
            'if [ -n "$receipt" ]; then printf "%s\\n" "$rc" >> "$receipt" || exit 1; fi\n'
            'exit "$rc"\n'
        )
        script.chmod(0o755)
        subprocess.run([script, "test"], check=True, capture_output=True, timeout=65)
    return folder, {Path(name).stem: path.stem for name, path in names.items()}


def title_filename(path: Path) -> str:
    with path.open(encoding="utf-8") as document:
        title = document.readline().removeprefix("# ").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", title).strip("-")[:100]
    return f"{slug or 'document'}--{path.stem}.md"


def ask(q: dict, corpus: str, arm: str, repeat: int, folder: Path, names: dict) -> dict:
    model = AGENT_MODEL
    row = {"id": q["id"], "repeat": repeat, "arm": arm, "model": model, "error": None}
    text = MEMORY_PROMPT if arm == "memory" else PROMPT
    prompt = text.format(
        count=len(names), what=WHAT[corpus], how=HOW.get(arm, ""), question=q["question"]
    )
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        receipt = Path(tmp) / "search"
        try:
            run = claude(
                prompt,
                *TOOLS[arm],
                "--json-schema",
                schema(arm != "memory"),
                cwd=folder,
                model=model,
                search_receipt=receipt if arm == "index" else None,
            )
        except subprocess.TimeoutExpired as exc:
            runtime = verify_started_timeout(exc, model)
            run = {"output": None, "ended": "timeout", "calls": [], **runtime}
        searches = 0
        if arm == "index":
            events = receipt.read_text().splitlines() if receipt.exists() else []
            pending = 0
            for event in events:
                if event == "start":
                    pending += 1
                elif event == "0" and pending:
                    pending -= 1
                    searches += 1
                else:
                    raise StudyInterruptedError("Index query failed. Check the search server.")
            if pending and run["output"] is not None:
                raise StudyInterruptedError(
                    "Index query failed. Retry after checking the search server."
                )
            if run["output"] is not None and not searches:
                raise StudyInterruptedError("Index arm finished without a successful query")
    output = run.pop("output")
    calls = run.pop("calls")
    row["seconds"] = round(time.monotonic() - start, 1)
    if output is None:
        # A per-question deadline is a miss. Infrastructure errors leave no row.
        row["error"], output = run["ended"], {}
    files = output.get("files", [])
    answer = output.get("answer", "")
    if (
        not isinstance(answer, str)
        or not isinstance(files, list)
        or len(files) > 5
        or (row["error"] is None and ("answer" not in output or (names and "files" not in output)))
    ):
        raise StudyInterruptedError("Claude Code returned an invalid answer")
    if any(not isinstance(f, str) for f in files):
        raise StudyInterruptedError("Claude Code returned an invalid filename")
    found = [names.get(PurePath(f).name.removesuffix(".md"), "") for f in files]
    outside = [c for c in calls if call_leaves_exam(c, folder)]
    if outside:
        raise StudyInterruptedError("Tool call referred to a path outside the exam folder")
    return {
        **row,
        "found": found,
        "recall5": None if arm == "memory" else recall_at_5(q["needed"], found),
        "answer": answer,
        "tool_calls": len(calls),
        "searches": searches,
        "calls_outside_the_folder": len(outside),
        **{
            k: run[k]
            for k in (
                "search_timeouts",
                "tokens_in",
                "tokens_out",
                "list_price_usd",
                "resolved_model",
                "cli_version",
            )
            if k in run
        },
    }


def call_leaves_exam(call: dict, folder: Path) -> bool:
    data = json.loads(call["input"])
    if call["tool"] in {"Grep", "Glob", "Read"}:
        location = data.get("file_path", data.get("path", "."))
        return not (folder / location).resolve().is_relative_to(folder.resolve())
    return call["tool"] not in {"Bash", "StructuredOutput"}


def validate_checkpoint(rows: list[dict], ids: set[str], arm: str) -> dict[tuple, dict]:
    repeats = REPEATS if arm in {"files", "index"} else (1,)
    for row in rows:
        if (
            row["id"] not in ids
            or type(row["repeat"]) is not int
            or row["repeat"] not in repeats
            or row["arm"] != arm
            or row["model"] != AGENT_MODEL
            or row.get("error") not in (None, "timeout")
            or row.get("calls_outside_the_folder", 0) != 0
        ):
            raise ValueError(f"Unexpected or untrustworthy row for {arm}: {row['id']}")
    return unique_rows(rows, "id", "repeat")


def run(corpus: str, arm: str, repeat: int, limit: int) -> None:
    out = RESULTS / f"agent-{corpus}-{arm}.jsonl"
    questions = study_sample(corpus)
    identity = study_id(corpus)
    rows = read_rows(out)
    check_run(rows, identity)
    done = validate_checkpoint(rows, {q["id"] for q in questions}, arm)
    pending = [q for q in questions if (q["id"], repeat) not in done][:limit]
    if pending:
        folder, names = exam_folder(corpus, arm, identity)
        for q in pending:
            rows.append({**ask(q, corpus, arm, repeat, folder, names), "study_id": identity})
            check_run(rows, identity)
            save_rows(out, rows)
    print(f"{corpus} {arm} repeat {repeat}: saved {len(pending)} more rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("wixqa", "techqa"))
    parser.add_argument("arm", choices=("files", "index", "memory", "files-titles"))
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    if args.arm == "files-titles" and args.corpus != "techqa":
        parser.error("files-titles is the TechQA control")
    repeats = REPEATS if args.arm in {"files", "index"} else (1,)
    if args.repeat not in repeats or args.limit < 1:
        parser.error("invalid repeat or limit")
    with exclusive_run():
        run(args.corpus, args.arm, args.repeat, args.limit)


if __name__ == "__main__":
    main()
