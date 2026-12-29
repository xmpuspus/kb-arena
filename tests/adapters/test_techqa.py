"""TechQA: the answerable questions, and a zip that is treated as hostile.

No test here downloads anything. The fixtures are a tiny zip and a tiny
question file, and their digests replace the pinned digests.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from kb_arena.adapters import ADAPTERS, ChecksumMismatchError, fetching, techqa
from kb_arena.adapters.techqa import TechQAAdapter
from kb_arena.benchmark.questions import load_questions
from kb_arena.ingest.parsers.markdown import MarkdownParser
from kb_arena.settings import settings

DOCS = {
    "corpus/swg21587267.txt": "Title: IBM Restarting the queue manager\nText:\nRun strmqm.",
    "corpus/SSWG123.txt": "Title: IBM Clearing the cache\nText:\n# not a heading\nDelete it.",
}


def _row(qid: str, filename: str, impossible: bool = False) -> dict:
    return {
        "id": qid,
        "question": f"question {qid}",
        "answer": "" if impossible else f"answer {qid}",
        "is_impossible": impossible,
        "contexts": [] if impossible else [{"filename": filename, "text": "unused"}],
    }


ROWS = [
    _row("TRAIN_Q000", "swg21587267.txt"),
    _row("TRAIN_Q001", "swg21587267.txt", impossible=True),
    _row("TRAIN_Q002", "SSWG123.txt"),
]


def _write_source(folder: Path, docs=DOCS, rows=ROWS) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "corpus.zip", "w") as archive:
        archive.writestr("corpus/", "")
        for name, text in docs.items():
            archive.writestr(name, text)
    (folder / "train.json").write_text(json.dumps(rows))
    return folder


def _pin(monkeypatch, source: Path) -> None:
    pinned = tuple(
        dataclasses.replace(f, sha256=hashlib.sha256((source / f.name).read_bytes()).hexdigest())
        for f in TechQAAdapter.files
    )
    monkeypatch.setattr(TechQAAdapter, "files", pinned)


def _source(tmp_path, monkeypatch, **content) -> Path:
    folder = _write_source(tmp_path / "source", **content)
    _pin(monkeypatch, folder)
    return folder


def _refused(tmp_path, source: Path, match: str) -> None:
    destination = tmp_path / "out" / "techqa"
    with pytest.raises(fetching.FetchError, match=match):
        TechQAAdapter().build(destination, source=source)
    assert list(destination.parent.iterdir()) == []


def test_the_pinned_files_and_terms():
    template = ADAPTERS["techqa"]().manifest_template()

    assert template.license == "Apache-2.0"
    assert template.revision == "0b5bbc84b7f07d6d09d063130e90b716d8d4a32a"
    assert "github.com/ibm/techqa" in template.attribution
    assert {f.name: f.sha256 for f in TechQAAdapter.files} == {
        "corpus.zip": "c06aa287dcc1abf8db6b49b8495df095db73342d729f6451ac330785245d10be",
        "train.json": "69d97231509482ed6bd5ec1c4bc0607acb82a88d11169eb8383592d0ca8b93c7",
    }
    assert all(template.revision in f.url for f in TechQAAdapter.files)


def test_a_good_build_keeps_the_ids_and_only_answerable_questions(tmp_path, monkeypatch):
    source = _source(tmp_path, monkeypatch)
    names = {f.url: f.name for f in TechQAAdapter.files}
    monkeypatch.setattr(
        fetching, "download", lambda url, path, cap: shutil.copyfile(source / names[url], path)
    )
    monkeypatch.setattr(settings, "datasets_path", str(tmp_path / "datasets"))
    destination = tmp_path / "datasets" / "techqa"

    manifest = TechQAAdapter().build(destination)

    assert (manifest.documents, manifest.questions) == (2, 2)
    assert sorted(p.name for p in (destination / "raw").iterdir()) == [
        "SSWG123.md",
        "swg21587267.md",
    ]
    assert (destination / "raw" / "swg21587267.md").read_text() == (
        "# IBM Restarting the queue manager\n\n" + DOCS["corpus/swg21587267.txt"] + "\n"
    )
    questions = {q.id: q for q in load_questions("techqa")}
    assert sorted(questions) == ["techqa-TRAIN_Q000", "techqa-TRAIN_Q002"]
    first = questions["techqa-TRAIN_Q000"]
    assert first.ground_truth.answer == "answer TRAIN_Q000"
    assert first.review_status == "unspecified"
    assert (first.tier, first.hops) == (1, 1)


def test_the_refs_are_the_ids_the_parser_gives_the_files(tmp_path, monkeypatch):
    source = _source(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "datasets_path", str(tmp_path / "datasets"))
    destination = tmp_path / "datasets" / "techqa"
    TechQAAdapter().build(destination, source=source)

    parsed = {
        doc.id
        for path in (destination / "raw").iterdir()
        for doc in MarkdownParser().parse(path, "techqa")
    }

    refs = {ref for q in load_questions("techqa") for ref in q.ground_truth.source_refs}
    assert refs == parsed == {"sswg123", "swg21587267"}


@pytest.mark.parametrize(
    "member",
    [
        "corpus/../escape.txt",
        "../escape.txt",
        "/etc/escape.txt",
        "corpus/sub/escape.txt",
        "corpus\\..\\escape.txt",
    ],
)
def test_a_hostile_zip_member_is_refused(tmp_path, monkeypatch, member):
    source = _source(tmp_path, monkeypatch, docs={**DOCS, member: "x"})

    _refused(tmp_path, source, "zip member")

    assert not list(tmp_path.rglob("escape*"))


def test_an_oversized_zip_is_refused(tmp_path, monkeypatch):
    source = _source(tmp_path, monkeypatch)
    monkeypatch.setattr(techqa, "MAX_UNCOMPRESSED_BYTES", 10)

    _refused(tmp_path, source, "uncompressed")


def test_two_ids_that_differ_only_in_case_are_refused(tmp_path, monkeypatch):
    docs = {**DOCS, "corpus/sswg123.txt": "x"}
    source = _source(tmp_path, monkeypatch, docs=docs)

    _refused(tmp_path, source, "sswg123")


def test_a_question_that_names_a_missing_document_is_refused(tmp_path, monkeypatch):
    source = _source(tmp_path, monkeypatch, rows=[_row("TRAIN_Q009", "gone.txt")])

    _refused(tmp_path, source, "gone")


@pytest.mark.parametrize("name", ["corpus.zip", "train.json"])
def test_a_wrong_digest_leaves_nothing_behind(tmp_path, monkeypatch, name):
    source = _source(tmp_path, monkeypatch)
    (source / name).write_bytes(b"not what was pinned")
    destination = tmp_path / "out" / "techqa"

    with pytest.raises(ChecksumMismatchError):
        TechQAAdapter().build(destination, source=source)

    assert list(destination.parent.iterdir()) == []


def test_a_source_folder_without_the_file_is_refused(tmp_path, monkeypatch):
    source = _source(tmp_path, monkeypatch)
    (source / "train.json").unlink()

    _refused(tmp_path, source, "train.json")
