"""The shared path for the adapters that fetch when the user runs the command.

Only a set whose licence allows redistribution goes here. Each file is pinned to
a revision and a digest, and the digest is checked before the file is read. The
corpus is staged beside the destination and moved in last, so a failure leaves
no half-written corpus.
"""

from __future__ import annotations

import hashlib
import tempfile
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

from kb_arena.adapters.base import DatasetAdapter
from kb_arena.models.adapter import DatasetManifest
from kb_arena.models.benchmark import GroundTruth, Question


class FetchError(RuntimeError):
    """The data did not arrive, or is not safe to unpack."""


@dataclass(frozen=True)
class SourceFile:
    """One pinned file. `name` is also what a `--source` folder has to hold."""

    name: str
    url: str
    sha256: str
    max_bytes: int


def _require_https(request: httpx.Request) -> None:
    if request.url.scheme != "https":
        raise FetchError(f"refusing {request.url}: only https is fetched")


def download(
    url: str, path: Path, max_bytes: int, transport: httpx.BaseTransport | None = None
) -> None:
    """Stream `url` to `path`, and stop when it grows past `max_bytes`."""
    try:
        with (
            httpx.Client(
                follow_redirects=True,
                timeout=60.0,
                transport=transport,
                # Runs for every redirect hop too, not only the first URL.
                event_hooks={"request": [_require_https]},
            ) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            size = 0
            with path.open("wb") as handle:
                for block in response.iter_bytes():
                    size += len(block)
                    if size > max_bytes:
                        raise FetchError(f"{url} is larger than {max_bytes} bytes")
                    handle.write(block)
    except httpx.HTTPError as exc:
        raise FetchError(f"could not download {url}: {exc}") from exc


def question(
    question_id: str, text: str, answer: str, refs: Sequence[str], *, reviewed_by: str = ""
) -> dict:
    """One question as the YAML loader reads it."""
    model = Question(
        id=question_id,
        tier=1,
        type="factoid",
        hops=min(max(len(refs), 1), 5),
        question=text,
        ground_truth=GroundTruth(answer=answer, source_refs=list(refs)),
        review_status="human-reviewed" if reviewed_by else "unspecified",
        reviewed_by=reviewed_by,
    )
    return model.model_dump(exclude_defaults=True)


class FetchingAdapter(DatasetAdapter):
    """Fetch pinned files, check them, and write a corpus."""

    fetches = True
    files: tuple[SourceFile, ...]

    @abstractmethod
    def write_corpus(self, paths: dict[str, Path], raw: Path) -> tuple[int, dict[str, list[dict]]]:
        """Write one markdown file per document under `raw`.

        Returns the document count and the questions for each YAML file name.
        """

    def build(self, destination: Path, source: Path | None = None) -> DatasetManifest:
        if destination.is_symlink() or (
            destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
        ):
            raise FetchError(f"{destination} already holds data. Choose an empty --destination.")
        destination.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{self.name}-") as tmp:
            paths = self._gather(Path(tmp), source)
            staged = Path(tmp) / "corpus"
            staged.mkdir()
            (staged / "raw").mkdir()
            (staged / "questions").mkdir()
            documents, question_files = self.write_corpus(paths, staged / "raw")
            for name, entries in question_files.items():
                (staged / "questions" / name).write_text(
                    yaml.safe_dump(entries, allow_unicode=True, sort_keys=False),
                    encoding="utf-8",
                )

            # The digest of the `shasum -a 256` listing, so one value covers every file.
            listing = "".join(f"{f.sha256}  {f.name}\n" for f in self.files)
            manifest = DatasetManifest(
                **{
                    **self.manifest_template().model_dump(),
                    "checksum_sha256": hashlib.sha256(listing.encode()).hexdigest(),
                    "cache_path": str(destination.resolve()),
                    "documents": documents,
                    "questions": sum(len(entries) for entries in question_files.values()),
                }
            )
            (staged / "source-manifest.json").write_text(
                manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )

            staged.rename(destination)
        return manifest

    def _gather(self, staged: Path, source: Path | None) -> dict[str, Path]:
        paths = {}
        for pinned in self.files:
            path = staged / pinned.name
            if source is None:
                download(pinned.url, path, pinned.max_bytes)
            else:
                local = source / pinned.name
                if not local.is_file():
                    raise FetchError(f"{source} has no file named {pinned.name}")
                # Parse the same private copy whose digest we verify below.
                with local.open("rb") as reader, path.open("xb") as writer:
                    while block := reader.read(1024 * 1024):
                        if writer.tell() + len(block) > pinned.max_bytes:
                            raise FetchError(f"{local} is larger than {pinned.max_bytes} bytes")
                        writer.write(block)
            self.verify(path, pinned.sha256)
            paths[pinned.name] = path
        return paths
