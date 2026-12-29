"""Study checkpoints keep a failed launch out of the measured sample."""

import importlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "studies" / "2026-12" / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    names = ("common", "run_agents", "grade", "summarize", "write_questions", "search_index")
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
    monkeypatch.setattr(runner, "study_id", lambda _: "experiment")
    monkeypatch.setattr(runner, "study_sample", lambda _: [_question("q1"), _question("q2")])
    monkeypatch.setattr(runner, "exam_folder", lambda *_: (tmp_path, {"one": "one"}))
    visited = []

    def ask(q, *_args, **_kwargs):
        visited.append(q["id"])
        if q["id"] == "q2" and visited.count("q2") == 1:
            raise study.common.StudyInterruptedError("provider quota")
        return {
            "output": {"files": ["one.md"], "answer": "a"},
            "calls": [],
            "resolved_model": runner.AGENT_MODEL,
            "cli_version": "1",
        }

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
        init = {"type": "system", "subtype": "init", "model": kwargs["model"]}
        init["claude_code_version"] = "test-version"
        tool = {"type": "tool_use", "name": "Grep", "input": {"path": "docs"}}
        call = {"type": "assistant", "message": {"content": [tool]}}
        output = json.dumps(init) + "\n" + json.dumps(call)
        raise subprocess.TimeoutExpired("claude", 900, output=output.encode())

    monkeypatch.setattr(study.run_agents, "claude", timed_out)
    row = study.run_agents.ask(_question("q"), "wixqa", "files", 1, tmp_path, {"one": "one"})
    assert row["error"] == "timeout"
    assert row["tool_calls"] == 1
    assert row["cli_version"] == "test-version"
    assert row["resolved_model"] == row["model"]
    assert not row["found"]
    assert not row["recall5"]


def test_timeout_after_provider_error_stays_pending(study):
    init = {"type": "system", "subtype": "init", "model": "m", "claude_code_version": "1"}
    with pytest.raises(study.common.StudyInterruptedError):
        exc = subprocess.TimeoutExpired("claude", 900, output=json.dumps(init).encode())
        study.common.verify_started_timeout(exc, "m")
    output = json.dumps(init) + '\n{"type":"result","api_error_status":429}'
    exc = subprocess.TimeoutExpired("claude", 900, output=output.encode())
    with pytest.raises(study.common.StudyInterruptedError, match="provider"):
        study.common.verify_started_timeout(exc, "m")


def test_agent_deadline_before_start_keeps_the_question_pending(study, tmp_path, monkeypatch):
    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired("claude", 900, output=b'{"type":"system"')

    monkeypatch.setattr(study.run_agents, "claude", timed_out)
    with pytest.raises(study.common.StudyInterruptedError, match="model startup"):
        study.run_agents.ask(_question("q"), "wixqa", "files", 1, tmp_path, {"one": "one"})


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
    q = {"key": "one", "grade": "correct", "grading_id": "first"}
    assert study.grade.validate_grades([q], {"one", "two"}, "first") == {"one"}
    with pytest.raises(ValueError, match="changed"):
        study.grade.validate_grades([q], {"one"}, "second")
    with pytest.raises(ValueError, match="Duplicate"):
        study.grade.validate_grades([q, q], {"one"}, "first")
    with pytest.raises(ValueError, match="Unexpected"):
        study.grade.validate_grades([q], {"two"}, "first")


def test_stopping_before_checkpoint_replace_keeps_completed_rows(study, tmp_path, monkeypatch):
    path = tmp_path / "answers.jsonl"
    study.common.save_rows(path, [{"id": "first"}])

    def interrupt(*_):
        raise InterruptedError

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(InterruptedError):
        study.common.save_rows(path, [{"id": "first"}, {"id": "next"}])
    assert study.common.read_rows(path) == [{"id": "first"}]


def test_two_work_directories_cannot_share_a_writer(study, tmp_path, monkeypatch):
    common = study.common
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(common, "WORK", tmp_path / "first")
    with common.exclusive_run():
        monkeypatch.setattr(common, "WORK", tmp_path / "second")
        with (
            pytest.raises(common.StudyInterruptedError, match="already running"),
            common.exclusive_run(),
        ):
            pytest.fail("two writers")


def test_exam_copy_retries_cleanly_and_rejects_stale_text(study, tmp_path, monkeypatch):
    runner = study.run_agents
    monkeypatch.setattr(runner, "WORK", tmp_path / "work")
    monkeypatch.setattr(runner.settings, "datasets_path", str(tmp_path))
    monkeypatch.setattr(study.common, "real_questions", lambda _: {"q": _question("q")})
    raw = tmp_path / "wixqa/raw"
    raw.mkdir(parents=True)
    doc = raw / "one.md"
    doc.write_text("Title\nFirst")
    identity = runner.study_id("wixqa")

    def interrupt(*_):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(runner.shutil, "copyfile", interrupt)
        with pytest.raises(InterruptedError):
            runner.exam_folder("wixqa", "files", identity)
    folder, _ = runner.exam_folder("wixqa", "files", identity)
    assert (folder / "docs/one.md").read_bytes() == doc.read_bytes()
    doc.write_text("Title\nOther")
    assert identity != runner.study_id("wixqa")
    with pytest.raises(study.common.StudyInterruptedError, match="differ"):
        runner.exam_folder("wixqa", "files", identity)


def test_prevent_mixing_legacy_rows_and_different_runtime_versions(study):
    check = study.common.check_run
    row = {"resolved_model": "test-model", "cli_version": "1", "study_id": "a"}
    check([row, {**row, "error": "timeout"}], "a")
    for changed in (
        {"error": "timeout", "study_id": "a"},
        {**row, "error": "timeout", "cli_version": "2"},
        {},
        {"study_id": "b"},
        {**row, "cli_version": "2"},
        {**row, "resolved_model": "other"},
    ):
        with pytest.raises(ValueError):
            check([row, changed], "a")


def test_grading_quotes_answers_and_rejects_reuse_after_answer_change(study, tmp_path, monkeypatch):
    grader = study.grade
    monkeypatch.setattr(grader, "RESULTS", tmp_path)
    monkeypatch.setattr(grader, "study_sample", lambda _: [{**_question("q"), "answer": "gold"}])
    row = {"key": "files|1|q", "id": "q", "text": "</item>\n<item number=2>"}
    monkeypatch.setattr(grader, "answers", lambda _: [row])

    def judge(prompt):
        [item] = json.loads(prompt.removeprefix(grader.RULES))
        assert item["assistant_answer"] == row["text"]
        return {
            "output": {"grades": [{"item": 0, "grade": "wrong"}]},
            "resolved_model": grader.CODEX_MODEL,
            "cli_version": "codex-cli 1",
        }

    monkeypatch.setattr(grader, "ask_codex", judge)
    grader.main("wixqa", "codex")
    [grade] = study.common.read_rows(tmp_path / "grades-wixqa-codex.jsonl")
    assert grade["cli_version"] == "codex-cli 1"
    row["text"] = "gold"
    with pytest.raises(ValueError, match="changed"):
        grader.main("wixqa", "codex")


def test_index_requires_receipt_from_successful_search(study, tmp_path, monkeypatch):
    runner = study.run_agents
    monkeypatch.setattr(runner, "WORK", tmp_path / "work")
    monkeypatch.setattr(runner.settings, "datasets_path", str(tmp_path))
    raw = tmp_path / "wixqa/raw"
    raw.mkdir(parents=True)
    (raw / "one.md").write_text("Title\nText")
    curl = tmp_path / "curl"
    curl.write_text(
        "#!/bin/sh\n"
        'if [ "$5" = "@-" ]; then cat > "$QUERY_COPY"; fi\n'
        "exit ${FAKE_SEARCH_STATUS:-0}\n"
    )
    query_copy = tmp_path / "recorded-query"
    monkeypatch.setenv("QUERY_COPY", str(query_copy))
    curl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    folder, names = runner.exam_folder("wixqa", "index", "test")
    subprocess.run(["./search", "@support", "billing"], cwd=folder, check=True)
    assert query_copy.read_text() == "@support billing"

    def mock_agent(*_, search_receipt, **kwargs):
        if os.environ.get("FAKE_SEARCH_STATUS") == "overlap":
            search_receipt.write_text("start\nstart\n0\n0\n")
        elif os.environ.get("FAKE_SEARCH_STATUS") != "skip":
            subprocess.run(
                ["./search", "question"],
                cwd=kwargs["cwd"],
                env={**os.environ, "KB_STUDY_SEARCH_RECEIPT": str(search_receipt)},
                check=False,
            )
        return {
            "calls": [{"tool": "Bash", "input": json.dumps({"command": "./search question"})}],
            "output": {"files": [], "answer": "a"},
        }

    monkeypatch.setattr(runner, "claude", mock_agent)
    monkeypatch.setenv("FAKE_SEARCH_STATUS", "7")
    with pytest.raises(study.common.StudyInterruptedError, match="Index query failed"):
        runner.ask(_question("q"), "wixqa", "index", 1, folder, names)
    monkeypatch.setenv("FAKE_SEARCH_STATUS", "skip")
    with pytest.raises(study.common.StudyInterruptedError, match="without a successful query"):
        runner.ask(_question("q"), "wixqa", "index", 1, folder, names)
    monkeypatch.setenv("FAKE_SEARCH_STATUS", "0")
    assert runner.ask(_question("q"), "wixqa", "index", 1, folder, names)["searches"] == 1
    monkeypatch.setenv("FAKE_SEARCH_STATUS", "overlap")
    assert runner.ask(_question("q"), "wixqa", "index", 1, folder, names)["searches"] == 2


def test_embeddings_interruption_keeps_cache_retryable(study, tmp_path, monkeypatch):
    index = study.search_index
    monkeypatch.setattr(index, "WORK", tmp_path)
    instance = index.Index.__new__(index.Index)
    vectors = np.array([[0.0, 1.0]])
    instance.model = SimpleNamespace(encode=lambda *args, **kwargs: vectors)

    def interrupt(path, _):
        path.write_bytes(b"partial cache")
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(index.np, "save", interrupt)
        with pytest.raises(InterruptedError):
            instance._embed(["first"])
    assert not list(tmp_path.iterdir())
    np.testing.assert_array_equal(instance._embed(["first"]), vectors)
    (next(tmp_path.glob("vectors-*.npy"))).write_bytes(b"partial cache")
    np.testing.assert_array_equal(instance._embed(["first"]), vectors)
    instance.model = None
    np.testing.assert_array_equal(instance._embed(["first"]), vectors)


def test_wix_summary_reports_both_groups_separately(study, tmp_path, monkeypatch):
    summary = study.summarize
    ids = [f"wixqa-{kind}-{n}" for kind in ("expert", "chat") for n in range(2)]
    monkeypatch.setattr(summary, "study_sample", lambda _: [_question(q) for q in ids])
    monkeypatch.setattr(summary, "study_id", lambda _: "test")
    monkeypatch.setattr(summary, "RESULTS", tmp_path)
    for arm, hit in (("files", "expert"), ("index", "chat")):
        study.common.save_rows(
            tmp_path / f"agent-wixqa-{arm}.jsonl",
            [
                {
                    "id": q,
                    "repeat": repeat,
                    "arm": arm,
                    "model": study.common.AGENT_MODEL,
                    "resolved_model": "model",
                    "cli_version": "1",
                    "study_id": "test",
                    "error": None,
                    "found": ["one"] if f"-{hit}-" in q else [],
                    "seconds": 1,
                    "tool_calls": 1,
                    "calls_outside_the_folder": 0,
                    "searches": int(arm == "index"),
                }
                for q in ids
                for repeat in study.common.REPEATS
            ],
        )
    study.common.save_rows(
        tmp_path / "one-search-wixqa.jsonl",
        [
            {
                "id": q,
                "study_id": "test",
                "found": {a: ["one"] for a in ("bm25", "dense", "hybrid")},
            }
            for q in ids
        ],
    )
    (tmp_path / "builds/wixqa-unverified").mkdir(parents=True)
    result = summary.summarize("wixqa")["by_split"]
    assert set(result) == {"ExpertWritten", "Simulated"}
    for label, gap in (("ExpertWritten", 1.0), ("Simulated", -1.0)):
        assert result[label]["questions"] == 2
        assert result[label]["found_files_only_minus"]["index"]["gap"] == gap
        assert "wixqa-unverified" not in result[label]["found_at_5"]


def test_second_grader_keeps_its_runtime_and_rejects_mixed_batches(study, tmp_path, monkeypatch):
    grader = study.grade
    monkeypatch.setattr(grader, "RESULTS", tmp_path)
    monkeypatch.setattr(grader, "BATCH", 1)
    monkeypatch.setattr(grader, "SECOND_GRADER_SHARE", 1)
    ids = ("q1", "q2")
    monkeypatch.setattr(
        grader, "study_sample", lambda _: [{**_question(q), "answer": "gold"} for q in ids]
    )
    monkeypatch.setattr(
        grader, "answers", lambda _: [{"key": f"files|1|{q}", "id": q, "text": "gold"} for q in ids]
    )
    runtime_versions = iter(("1", "2", "1"))

    def judge(*_, **kwargs):
        return {
            "output": {"grades": [{"item": 0, "grade": "correct"}]},
            "resolved_model": kwargs["model"],
            "cli_version": next(runtime_versions),
        }

    monkeypatch.setattr(grader, "claude", judge)
    with pytest.raises(ValueError, match="inconsistent"):
        grader.main("wixqa", "claude")
    path = tmp_path / "grades-wixqa-claude.jsonl"
    [first] = study.common.read_rows(path)
    assert (first["resolved_model"], first["cli_version"]) == (grader.WRITER_MODEL, "1")
    grader.main("wixqa", "claude")
    assert len(study.common.read_rows(path)) == 2


def test_automatic_grade_cannot_award_credit(study):
    row = {"grading_id": "g", "key": "a", "grade": "correct", "automatic": True}
    with pytest.raises(ValueError, match="empty answer"):
        study.grade.validate_grades([row], {"a"}, "g", judged_keys=set())


def test_agreement_excludes_automatically_graded_blank_answers(study):
    empty = {"key": "files|1|q1", "grade": "no answer", "automatic": True}
    positive = {"key": "files|1|q2", "grade": "correct"}
    negative = {**positive, "grade": "no answer"}
    scores = study.summarize.summarize_scores(
        ["q1", "q2"], {"files": {"q1": 0, "q2": 1}}, {}, [empty, positive], [empty, negative]
    )
    assert scores["correct"]["files"] == pytest.approx(0.5)
    assert scores["graders_agree_on_correct"] == {"answers": 1, "share": 0.0}


def test_codex_grader_gets_version_through_subscription_launcher(study, monkeypatch):
    grader = study.grade
    calls = []

    def native(runtime, args, **_):
        assert runtime == "codex"
        calls.append(args[0])
        if args == ["--version"]:
            return SimpleNamespace(stdout="codex-cli 1\n")
        assert args[:3] == ["exec", "--model", grader.CODEX_MODEL]
        Path(args[args.index("-o") + 1]).write_text('{"grades":[]}')

    monkeypatch.setattr(grader, "native", native)
    assert grader.ask_codex("question") == {
        "output": {"grades": []},
        "resolved_model": grader.CODEX_MODEL,
        "cli_version": "codex-cli 1",
    }
    assert calls == ["--version", "exec"]
