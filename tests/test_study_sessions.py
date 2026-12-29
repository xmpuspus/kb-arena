"""Study checkpoints keep a failed launch out of the measured sample."""

import importlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def study(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "studies" / "2026-12" / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    names = ("common", "run_agents", "grade", "summarize", "write_questions")
    return SimpleNamespace(**{name: importlib.import_module(name) for name in names})


def _question(question: str) -> dict:
    return {"id": question, "question": question, "needed": ["one"]}


def test_native_cli_requires_subscription_launcher_and_rejects_failure(
    study, tmp_path, monkeypatch
):
    common = study.common
    monkeypatch.delenv("KB_STUDY_LAUNCHER", raising=False)
    with pytest.raises(common.StudyInterruptedError, match="KB_STUDY_LAUNCHER"):
        common.native("claude", ["-p"])
    launcher = tmp_path / "guard.py"
    launcher.touch()
    monkeypatch.setenv("KB_STUDY_LAUNCHER", str(launcher))

    def run(command, **kwargs):
        assert command[1:] == [str(launcher), "claude", "--", "-p"]
        return subprocess.CompletedProcess(command, 1, "", "rate limit")

    monkeypatch.setattr(common.subprocess, "run", run)
    with pytest.raises(common.StudyInterruptedError, match="exited with code 1"):
        common.native("claude", ["-p"])


def test_agent_resume_keeps_first_row_and_retries_interruption(study, tmp_path, monkeypatch):
    runner = study.run_agents
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    monkeypatch.setattr(runner, "study_sample", lambda _: [_question("q1"), _question("q2")])
    monkeypatch.setattr(runner, "exam_folder", lambda *_: (tmp_path, {"one": "one"}))
    visited = []

    def ask(q, *_args, **_kwargs):
        visited.append(q["id"])
        if q["id"] == "q2" and visited.count("q2") == 1:
            raise study.common.StudyInterruptedError("provider quota")
        return {"output": {"files": ["one.md"], "answer": "a"}, "calls": []}

    def claude(prompt, *_args, **_kwargs):
        return ask({"id": "q1" if "<question>\nq1" in prompt else "q2"})

    monkeypatch.setattr(runner, "claude", claude)
    with pytest.raises(study.common.StudyInterruptedError, match="quota"):
        runner.run("wixqa", "files", 1, 2)
    path = tmp_path / "agent-wixqa-files.jsonl"
    assert [r["id"] for r in study.common.read_rows(path)] == ["q1"]
    runner.run("wixqa", "files", 1, 1)
    assert [r["id"] for r in study.common.read_rows(path)] == ["q1", "q2"]
    assert visited == ["q1", "q2", "q2"]


def test_agent_deadline_counts_as_a_miss(study, tmp_path, monkeypatch):
    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired("claude", 900)

    monkeypatch.setattr(study.run_agents, "claude", timed_out)
    row = study.run_agents.ask(_question("q"), "wixqa", "files", 1, tmp_path, {"one": "one"})
    assert row["error"] == "timeout"
    assert not row["found"]
    assert not row["recall5"]


def test_exam_read_accepts_absolute_source_path_and_structured_output(study, tmp_path):
    folder = tmp_path / "exam"
    inside = folder / "docs" / "one.md"
    outside = folder / ".." / "key.yaml"

    def read(path):
        return {"tool": "Read", "input": json.dumps({"file_path": str(path)})}

    check = study.run_agents.call_leaves_exam
    assert not check(read(inside), folder)
    assert check(read(outside), folder)
    assert not check({"tool": "StructuredOutput", "input": "{}"}, folder)


def test_summary_rejects_partial_comparison_and_mixed_models(study, tmp_path, monkeypatch):
    summary = study.summarize
    monkeypatch.setattr(summary, "study_sample", lambda _: [_question("q1")])
    monkeypatch.setattr(summary, "RESULTS", tmp_path)
    path = tmp_path / "agent-wixqa-files.jsonl"
    row = {"id": "q1", "arm": "files", "model": study.common.AGENT_MODEL, "repeat": 1}
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="1/3 rows"):
        summary.summarize("wixqa")
    path.write_text(json.dumps({**row, "model": "different"}) + "\n")
    with pytest.raises(ValueError, match="Untrustworthy|untrustworthy"):
        summary.summarize("wixqa")


@pytest.mark.parametrize("indices", [[0], [0, 0], [0, True], [1, 2]])
def test_numbered_batches_reject_invalid_or_missing_items(study, indices):
    output = {"questions": [{"n": i, "question": "why?"} for i in indices]}
    with pytest.raises(study.common.StudyInterruptedError):
        study.common.numbered_output(output, "questions", "n", 2)


def test_grade_checkpoint_rejects_unknown_key_and_duplicate(study):
    q = {"key": "one", "grade": "correct"}
    assert study.grade.validate_grades([q], {"one", "two"}) == {"one"}
    with pytest.raises(ValueError, match="Duplicate"):
        study.grade.validate_grades([q, q], {"one"})
    with pytest.raises(ValueError, match="Unexpected"):
        study.grade.validate_grades([q], {"two"})
