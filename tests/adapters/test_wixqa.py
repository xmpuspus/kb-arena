"""WixQA: the fetch, the digests, and a corpus the Retriever Lab can score.

No test here downloads anything. The fixtures are tiny files with the same keys
as the released ones, and their digests replace the pinned digests.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from kb_arena.adapters import ADAPTERS, ChecksumMismatchError, fetching
from kb_arena.adapters.wixqa import WixQAAdapter
from kb_arena.benchmark.questions import load_questions
from kb_arena.cli import app
from kb_arena.settings import settings


def _article(article_id: str, slug: str, title: str, text: str) -> dict:
    return {
        "id": article_id,
        "url": f"https://support.wix.com/en/article/{slug}",
        "contents": text,
        "title": title,
        "html_content": "",
        "article_type": "article",
    }


ARTICLES = [
    _article("a1", "Connecting-a-Domain", "Connecting a domain", "Point the nameservers at Wix."),
    _article("a2", "refunding-an-order", "Refunding an order", "Open the order and click refund."),
    _article("a3", "adding-a-blog", "Adding a blog", "Add the blog app from the market."),
    _article("a4", "refunding-an-order", "Refunds again", "A second page with the same slug."),
]
EXPERT = [
    {"question": "How do I point nameservers?", "answer": "Edit them.", "article_ids": ["a1"]}
]
CHAT = [
    {
        "question": "refund an order and add a blog?",
        "answer": "Both.",
        "article_ids": ["a2", "a3"],
    }
]


def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def _write_source(folder: Path, articles=ARTICLES, expert=EXPERT, chat=CHAT) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "corpus.jsonl").write_text(_jsonl(articles))
    (folder / "expert.jsonl").write_text(_jsonl(expert))
    (folder / "simulated.jsonl").write_text(_jsonl(chat))
    return folder


def _pin(monkeypatch, source: Path) -> None:
    pinned = tuple(
        dataclasses.replace(f, sha256=hashlib.sha256((source / f.name).read_bytes()).hexdigest())
        for f in WixQAAdapter.files
    )
    monkeypatch.setattr(WixQAAdapter, "files", pinned)


@pytest.fixture
def source(tmp_path, monkeypatch) -> Path:
    folder = _write_source(tmp_path / "source")
    _pin(monkeypatch, folder)
    return folder


def _mock_download(monkeypatch, source: Path) -> None:
    names = {f.url: f.name for f in WixQAAdapter.files}

    def fake(url, path, max_bytes):
        shutil.copyfile(source / names[url], path)

    monkeypatch.setattr(fetching, "download", fake)


def test_every_url_is_https_and_carries_the_pinned_revision():
    template = ADAPTERS["wixqa"]().manifest_template()

    assert template.license == "MIT"
    assert template.revision == "d662dc42479c14e202eccd832f8c4b66a035c4cc"
    for source_file in WixQAAdapter.files:
        assert source_file.url.startswith("https://huggingface.co/datasets/Wix/WixQA/resolve/")
        assert template.revision in source_file.url
        assert "synthetic" not in source_file.url


def test_a_good_build_writes_a_corpus_and_its_manifest(tmp_path, monkeypatch, source):
    _mock_download(monkeypatch, source)
    destination = tmp_path / "datasets" / "wixqa"

    manifest = WixQAAdapter().build(destination)

    assert (manifest.documents, manifest.questions) == (4, 2)
    assert (destination / "raw" / "connecting-a-domain.md").read_text() == (
        "# Connecting a domain\n\nPoint the nameservers at Wix.\n"
    )
    written = json.loads((destination / "source-manifest.json").read_text())
    assert written["revision"] == manifest.revision
    assert written["cache_path"] == str(destination.resolve())
    assert sorted(p.name for p in destination.iterdir()) == [
        "questions",
        "raw",
        "source-manifest.json",
    ]
    assert [p.name for p in destination.parent.iterdir()] == ["wixqa"]


def test_local_source_changes_after_verification_do_not_change_the_build(
    tmp_path, source, monkeypatch
):
    adapter = WixQAAdapter()
    verify = adapter.verify

    def change_original(path, expected):
        verify(path, expected)
        if path.name == "corpus.jsonl":
            (source / "corpus.jsonl").write_text(
                _jsonl([{**ARTICLES[0], "contents": "edited"}, *ARTICLES[1:]])
            )

    monkeypatch.setattr(adapter, "verify", change_original)
    destination = tmp_path / "wixqa"
    adapter.build(destination, source=source)
    assert "edited" in (source / "corpus.jsonl").read_text()
    assert ARTICLES[0]["contents"] in (destination / "raw/connecting-a-domain.md").read_text()


def test_duplicate_slugs_get_a_suffix(tmp_path, source):
    destination = tmp_path / "wixqa"

    WixQAAdapter().build(destination, source=source)

    names = sorted(p.stem for p in (destination / "raw").iterdir())
    assert names == [
        "adding-a-blog",
        "connecting-a-domain",
        "refunding-an-order",
        "refunding-an-order-1",
    ]


def test_a_hostile_url_cannot_leave_the_raw_folder(tmp_path, monkeypatch):
    articles = [_article("a1", "x/../../..", "Up", "text"), _article("a2", "%2e%2e%2fy", "E", "t")]
    expert = [{"question": "q", "answer": "a", "article_ids": ["a1"]}]
    folder = _write_source(tmp_path / "source", articles=articles, expert=expert, chat=[])
    _pin(monkeypatch, folder)

    WixQAAdapter().build(tmp_path / "out" / "wixqa", source=folder)

    raw = tmp_path / "out" / "wixqa" / "raw"
    written = sorted(p for p in (tmp_path / "out").rglob("*.md"))
    assert len(written) == 2
    assert all(p.parent == raw and not p.name.startswith(".") for p in written)


def test_questions_load_with_refs_answers_and_review_labels(tmp_path, monkeypatch, source):
    monkeypatch.setattr(settings, "datasets_path", str(tmp_path / "datasets"))
    WixQAAdapter().build(tmp_path / "datasets" / "wixqa", source=source)

    questions = {q.id: q for q in load_questions("wixqa")}

    assert sorted(questions) == ["wixqa-chat-000", "wixqa-expert-000"]
    expert = questions["wixqa-expert-000"]
    assert expert.ground_truth.answer == "Edit them."
    assert expert.ground_truth.source_refs == ["connecting-a-domain"]
    assert (expert.tier, expert.hops) == (1, 1)
    assert expert.review_status == "human-reviewed"
    assert expert.reviewed_by == "Wix support experts, per the WixQA dataset card"
    chat = questions["wixqa-chat-000"]
    assert chat.ground_truth.source_refs == ["refunding-an-order", "adding-a-blog"]
    assert chat.hops == 2
    assert (chat.review_status, chat.reviewed_by) == ("unspecified", "")


def test_hops_stop_at_five(tmp_path, monkeypatch):
    articles = [_article(f"a{i}", f"page-{i}", f"Page {i}", "text") for i in range(7)]
    expert = [{"question": "q", "answer": "a", "article_ids": [a["id"] for a in articles]}]
    folder = _write_source(tmp_path / "source", articles=articles, expert=expert, chat=[])
    _pin(monkeypatch, folder)
    monkeypatch.setattr(settings, "datasets_path", str(tmp_path / "datasets"))

    WixQAAdapter().build(tmp_path / "datasets" / "wixqa", source=folder)

    [question] = load_questions("wixqa")
    assert question.hops == 5
    assert len(question.ground_truth.source_refs) == 7


@pytest.mark.parametrize("name", ["corpus.jsonl", "expert.jsonl", "simulated.jsonl"])
def test_a_wrong_digest_leaves_nothing_behind(tmp_path, monkeypatch, source, name):
    (source / name).write_text("not what was pinned\n")
    _mock_download(monkeypatch, source)
    destination = tmp_path / "datasets" / "wixqa"

    with pytest.raises(ChecksumMismatchError):
        WixQAAdapter().build(destination)
    with pytest.raises(ChecksumMismatchError):
        WixQAAdapter().build(destination, source=source)

    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []


def test_a_failed_download_leaves_nothing_behind(tmp_path, monkeypatch, source):
    def fail(url, path, max_bytes):
        path.write_bytes(b"half a fi")
        raise fetching.FetchError("connection reset")

    monkeypatch.setattr(fetching, "download", fail)
    destination = tmp_path / "datasets" / "wixqa"

    with pytest.raises(fetching.FetchError):
        WixQAAdapter().build(destination)

    assert list(destination.parent.iterdir()) == []


def test_interruption_before_publish_leaves_empty_destination_retryable(
    tmp_path, source, monkeypatch
):
    destination = tmp_path / "wixqa"
    destination.mkdir()

    def interrupt(path, target):
        assert target == destination
        assert {p.name for p in path.iterdir()} == {"raw", "questions", "source-manifest.json"}
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(InterruptedError):
            WixQAAdapter().build(destination, source=source)
    assert not list(destination.iterdir())
    assert WixQAAdapter().build(destination, source=source).documents == 4


def test_an_existing_corpus_is_not_overwritten(tmp_path, source):
    destination = tmp_path / "wixqa"
    (destination / "questions").mkdir(parents=True)
    (destination / "questions" / "mine.yaml").write_text("[]\n")

    with pytest.raises(fetching.FetchError, match="already"):
        WixQAAdapter().build(destination, source=source)

    assert (destination / "questions" / "mine.yaml").read_text() == "[]\n"
    assert not (destination / "raw").exists()


def _serve(body: bytes, location: str = "") -> httpx.MockTransport:
    def handler(request):
        if location and request.url.scheme == "https":
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200, content=body)

    return httpx.MockTransport(handler)


def test_download_writes_the_body(tmp_path):
    path = tmp_path / "f"

    fetching.download("https://example.org/f", path, 10, transport=_serve(b"12345"))

    assert path.read_bytes() == b"12345"


def test_download_stops_at_the_size_cap(tmp_path):
    with pytest.raises(fetching.FetchError, match="larger than"):
        fetching.download("https://example.org/f", tmp_path / "f", 4, transport=_serve(b"12345"))


@pytest.mark.parametrize(
    ("url", "location"),
    [("http://example.org/f", ""), ("https://example.org/f", "http://example.org/g")],
)
def test_download_refuses_plain_http(tmp_path, url, location):
    with pytest.raises(fetching.FetchError, match="https"):
        fetching.download(url, tmp_path / "f", 10, transport=_serve(b"1", location))


def test_download_reports_an_http_error(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(404))

    with pytest.raises(fetching.FetchError, match="404"):
        fetching.download("https://example.org/f", tmp_path / "f", 10, transport=transport)


def test_the_command_prints_the_next_three_commands(tmp_path, monkeypatch, source):
    monkeypatch.setattr(settings, "datasets_path", str(tmp_path / "datasets"))
    destination = tmp_path / "datasets" / "wixqa"

    result = CliRunner().invoke(
        app,
        ["datasets", "--name", "wixqa", "--destination", str(destination), "--source", str(source)],
    )

    assert result.exit_code == 0, result.output
    assert f"kb-arena ingest {destination}/raw --corpus wixqa" in result.output
    assert "kb-arena build-vectors --corpus wixqa --strategy bm25" in result.output
    assert "kb-arena retriever-lab --corpus wixqa --strategies bm25" in result.output
    assert "KB_ARENA_DATASETS_PATH" not in result.output


def test_the_commands_name_the_datasets_path_when_it_differs(tmp_path, monkeypatch, source):
    monkeypatch.setattr(settings, "datasets_path", str(tmp_path / "datasets"))
    destination = tmp_path / "elsewhere" / "wix"

    result = CliRunner().invoke(
        app,
        ["datasets", "--name", "wixqa", "--destination", str(destination), "--source", str(source)],
    )

    prefix = f"KB_ARENA_DATASETS_PATH={destination.parent} kb-arena"
    assert result.output.count(prefix) == 3, result.output
    assert "--corpus wix " in result.output


def test_reserved_corpus_name_is_rejected_before_download(tmp_path, source):
    destination = tmp_path / "all"
    result = CliRunner().invoke(
        app,
        ["datasets", "--name", "wixqa", "--destination", str(destination), "--source", str(source)],
    )
    assert result.exit_code == 1
    assert "reserved" in result.output
    assert not destination.exists()


def test_the_command_reports_a_wrong_digest_without_a_traceback(tmp_path, source):
    (source / "corpus.jsonl").write_text("changed\n")

    result = CliRunner().invoke(
        app,
        [
            "datasets",
            "--name",
            "wixqa",
            "--destination",
            str(tmp_path / "wixqa"),
            "--source",
            str(source),
        ],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "cannot be cited" in " ".join(result.output.split())


def test_a_built_corpus_scores_above_zero_in_the_retriever_lab(tmp_path, monkeypatch, source):
    """The refs the adapter writes have to be the ids that ingest gives the files."""
    from kb_arena.benchmark.retriever_lab import run_retriever_lab
    from kb_arena.ingest.pipeline import run_ingest
    from kb_arena.strategies import build_vector_indexes

    monkeypatch.setattr(settings, "datasets_path", str(tmp_path / "datasets"))
    monkeypatch.setattr(settings, "results_path", str(tmp_path / "results"))
    destination = tmp_path / "datasets" / "wixqa"
    WixQAAdapter().build(destination, source=source)

    assert run_ingest(str(destination / "raw"), corpus="wixqa") == 4
    asyncio.run(build_vector_indexes(corpus="wixqa", strategy="bm25"))
    asyncio.run(run_retriever_lab(corpus="wixqa", strategies_filter="bm25", top_k=1))

    [report] = (tmp_path / "results").glob("run_*/retriever_lab.json")
    rows = {row["question_id"]: row for row in json.loads(report.read_text())["questions"]}
    top = rows["wixqa-expert-000"]
    assert top["retrieved"][0]["doc_id"] == "connecting-a-domain"
    assert top["recall_at_k"] == pytest.approx(1.0)
