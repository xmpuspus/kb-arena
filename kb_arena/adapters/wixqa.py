"""WixQA: Wix help-center articles and two human-facing question sets.

Cohen et al. (2025), arXiv 2505.08643. The dataset card publishes it under MIT.
The machine-written `wixqa_synthetic` split is left out on purpose.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from kb_arena.adapters.fetching import FetchingAdapter, SourceFile, question
from kb_arena.ingest.parsers.utils import unique_id
from kb_arena.models.adapter import DatasetManifest

WIXQA_URL = "https://huggingface.co/datasets/Wix/WixQA"
WIXQA_REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"
_RESOLVE = f"{WIXQA_URL}/resolve/{WIXQA_REVISION}"

# Local question file name, question id prefix, and who reviewed the answers.
_SPLITS = (
    ("expert.jsonl", "expert", "Wix support experts, per the WixQA dataset card"),
    ("simulated.jsonl", "chat", ""),
)


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _slug(url: str) -> str:
    """A file name from the last part of the article URL.

    The URL is data from outside, so only these characters reach the file system.
    Ingest leaves such a name unchanged, so it is also the document id.
    """
    segment = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1].lower()
    return re.sub(r"[^a-z0-9]+", "-", segment).strip("-")[:150] or "article"


class WixQAAdapter(FetchingAdapter):
    files = (
        SourceFile(
            "corpus.jsonl",
            f"{_RESOLVE}/wix_kb_corpus/wix_kb_corpus.jsonl",
            "46b852c60b85fb1828e7c6118bb56ba796eba99120a6b69c6b984c06e1c5e1fe",
            100_000_000,
        ),
        SourceFile(
            "expert.jsonl",
            f"{_RESOLVE}/wixqa_expertwritten/test.jsonl",
            "a1bb6888a8394f980bc88f0d09b873fcd283ff4c9782600bc203f8103c2f1bad",
            5_000_000,
        ),
        SourceFile(
            "simulated.jsonl",
            f"{_RESOLVE}/wixqa_simulated/test.jsonl",
            "9a2b9f42c081467b3de5bd92511e770bca3cc7977f169526fd78dd3c985ac4a8",
            5_000_000,
        ),
    )

    @property
    def name(self) -> str:
        return "wixqa"

    def manifest_template(self) -> DatasetManifest:
        return DatasetManifest(
            name=self.name,
            attribution=(
                "WixQA, Cohen et al. (2025), arXiv 2505.08643. Cite the paper and Wix/WixQA "
                "on Hugging Face."
            ),
            source_url=WIXQA_URL,
            revision=WIXQA_REVISION,
            license="MIT",
            license_url="https://opensource.org/license/mit",
            checksum_sha256="0" * 64,
            preprocessing_version="1",
            split_rules={
                "expert": "wixqa_expertwritten, ids wixqa-expert-NNN",
                "chat": "wixqa_simulated, ids wixqa-chat-NNN",
            },
            cache_path="",
            documents=0,
            questions=0,
        )

    def write_corpus(self, paths: dict[str, Path], raw: Path) -> tuple[int, dict[str, list[dict]]]:
        seen: set[str] = set()
        doc_ids: dict[str, str] = {}
        for article in _rows(paths["corpus.jsonl"]):
            name = unique_id(_slug(article["url"]), seen)
            doc_ids[article["id"]] = name
            title = " ".join(article["title"].split()) or name
            (raw / f"{name}.md").write_text(
                f"# {title}\n\n{article['contents']}\n", encoding="utf-8"
            )

        question_files = {
            f"{label}.yaml": [
                question(
                    f"wixqa-{label}-{index:03d}",
                    row["question"],
                    row["answer"],
                    [doc_ids[article_id] for article_id in row["article_ids"]],
                    reviewed_by=reviewed_by,
                )
                for index, row in enumerate(_rows(paths[file_name]))
            ]
            for file_name, label, reviewed_by in _SPLITS
        }
        return len(doc_ids), question_files
