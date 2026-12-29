"""TechQA-RAG-Eval: IBM technotes and the answerable TechQA questions.

NVIDIA publishes this packaging of IBM's TechQA under Apache-2.0.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from kb_arena.adapters.fetching import FetchError, FetchingAdapter, SourceFile, question
from kb_arena.ingest.parsers.utils import slugify
from kb_arena.models.adapter import DatasetManifest

TECHQA_URL = "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval"
TECHQA_REVISION = "0b5bbc84b7f07d6d09d063130e90b716d8d4a32a"
_RESOLVE = f"{TECHQA_URL}/resolve/{TECHQA_REVISION}"

# The pinned zip unpacks to about 105 MB.
MAX_UNCOMPRESSED_BYTES = 500_000_000
# An allowlist, so a traversal or absolute member name can never match.
_MEMBER = re.compile(r"corpus/([A-Za-z0-9_-]+)\.txt")


class TechQAAdapter(FetchingAdapter):
    files = (
        SourceFile(
            "corpus.zip",
            f"{_RESOLVE}/corpus.zip",
            "c06aa287dcc1abf8db6b49b8495df095db73342d729f6451ac330785245d10be",
            100_000_000,
        ),
        SourceFile(
            "train.json",
            f"{_RESOLVE}/train.json",
            "69d97231509482ed6bd5ec1c4bc0607acb82a88d11169eb8383592d0ca8b93c7",
            20_000_000,
        ),
    )

    @property
    def name(self) -> str:
        return "techqa"

    def manifest_template(self) -> DatasetManifest:
        return DatasetManifest(
            name=self.name,
            attribution=(
                "TechQA-RAG-Eval by NVIDIA, from IBM's TechQA (https://github.com/ibm/techqa). "
                "Cite both."
            ),
            source_url=TECHQA_URL,
            revision=TECHQA_REVISION,
            license="Apache-2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            checksum_sha256="0" * 64,
            preprocessing_version="1",
            split_rules={"train": "every question in train.json that is not marked is_impossible"},
            cache_path="",
            documents=0,
            questions=0,
        )

    def write_corpus(self, paths: dict[str, Path], raw: Path) -> tuple[int, dict[str, list[dict]]]:
        doc_ids = _unpack(paths["corpus.zip"], raw)
        entries = []
        for row in json.loads(paths["train.json"].read_text(encoding="utf-8")):
            if row["is_impossible"]:
                continue
            names = dict.fromkeys(context["filename"] for context in row["contexts"])
            missing = [name for name in names if name not in doc_ids]
            if missing:
                raise FetchError(f"{row['id']} names documents the zip lacks: {missing}")
            entries.append(
                question(
                    f"techqa-{row['id']}",
                    row["question"],
                    row["answer"],
                    [doc_ids[name] for name in names],
                )
            )
        return len(doc_ids), {"train.yaml": entries}


def _unpack(archive_path: Path, raw: Path) -> dict[str, str]:
    """Write one markdown file per member. Returns member file name to document id."""
    doc_ids: dict[str, str] = {}
    seen: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        # zipfile never reads past a member's declared size, so this bounds the output.
        if sum(info.file_size for info in members) > MAX_UNCOMPRESSED_BYTES:
            raise FetchError(f"the uncompressed zip is over {MAX_UNCOMPRESSED_BYTES} bytes")
        for info in members:
            match = _MEMBER.fullmatch(info.filename)
            if not match:
                raise FetchError(f"refusing zip member {info.filename!r}")
            stem = match[1]
            # Ingest lowercases the id, and a case-insensitive disk merges the files.
            doc_id = slugify(stem)
            if doc_id in seen:
                raise FetchError(f"two zip members share the document id {doc_id}")
            seen.add(doc_id)
            text = archive.read(info).decode("utf-8", errors="replace").strip()
            title = text.partition("\n")[0].removeprefix("Title:").strip() or stem
            (raw / f"{stem}.md").write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
            doc_ids[f"{stem}.txt"] = doc_id
    return doc_ids
