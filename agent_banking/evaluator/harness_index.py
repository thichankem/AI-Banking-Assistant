"""Build an isolated index only from a complete, verified A-Bank publication."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

from agent_banking.chunking.publication_io import atomic_json, file_hash
from agent_banking.chunking.run_chunking import load_published_chunks
from agent_banking.chunking.universal.extraction.sources import discover_documents, document_source_root
from agent_banking.config.settings import settings
from agent_banking.evaluator.index_knowledge import _isolated_index_path
from agent_banking.pipeline import BankingRAGPipeline
from agent_banking.vector_db.qdrant_store import publication_scope

_HARNESS = settings.get("evaluator.harness")
_CHUNKING_INPUT_PATH = settings.get("core.paths.chunking_input_relpath")


def build_index(publication: Path, index: Path, corpus: Path) -> dict:
    publication, corpus = (path.resolve() for path in (publication, corpus))
    index = _isolated_index_path(index, publication, corpus)
    if index.exists() and any(index.iterdir()):
        raise ValueError("Index destination must be empty")
    _, manifest = load_published_chunks(publication, require_ready=True, return_manifest=True)
    chunk_input_dir = settings.path(_CHUNKING_INPUT_PATH)
    corpus_root = document_source_root(corpus, chunk_input_dir)
    expected = {path.relative_to(corpus_root).as_posix(): path for path in discover_documents(corpus)}
    records = {item["rel_path"]: item for item in manifest["records"]}
    if not expected or set(expected) != set(records) or manifest["failed_files"]:
        raise ValueError("A-Bank publication does not cover all source documents")
    if any(records[name]["input_sha256"] != file_hash(path) for name, path in expected.items()):
        raise ValueError("A source document changed after publication")
    config = SimpleNamespace(
        ABANK_QDRANT_STORAGE_PATH=str(index),
        QDRANT_SERVER_URL="",
        QDRANT_SERVER_API_KEY="",
        TRACE_DIR=index.parent / str(_HARNESS["index_traces_dirname"]),
    )
    pipeline = BankingRAGPipeline(config=config)
    try:
        count = pipeline.ingest_published_chunks(publication, require_ready=True)
        points = pipeline.vector_store.count()
        if not count or points != count:
            raise ValueError("Unexpected point count in isolated collection")
    finally:
        pipeline.close()
    collection_name = settings.env("QDRANT_COLLECTION") or str(settings.get("vector_db.collection_name"))
    sqlite_path = (
        index
        / str(_HARNESS["qdrant_collection_dir"])
        / collection_name
        / str(_HARNESS["qdrant_sqlite_filename"])
    )
    with sqlite_path.open("rb") as contents:
        digest = file_digest(contents, "sha256").hexdigest()
    report = {"collection": collection_name, "points": points, "documents": len(records),
              "scope": publication_scope(publication), "index_digest": digest,
              "publication_digest": manifest["aggregate_sha256"]}
    atomic_json(index / str(_HARNESS["snapshot_filename"]), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=settings.path(_CHUNKING_INPUT_PATH))
    args = parser.parse_args()
    print(json.dumps(build_index(args.publication, args.index, args.corpus)))


if __name__ == "__main__":
    main()
