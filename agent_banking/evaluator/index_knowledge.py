"""Index verified tuning publications into an explicitly isolated Qdrant store."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from agent_banking.chunking.universal.enrichment.source_quality import annotate_page_quality
from agent_banking.config.settings import settings

_KB_CFG = settings.get("evaluator.knowledge_build")
_UNAVAILABLE_ISSUES = set(_KB_CFG["unavailable_image_issues"])
_EXCLUDED_ROLE = str(_KB_CFG["excluded_retrieval_role"])
PROJECT_ROOT = settings.ROOT_DIR
_CHUNKING_INPUT_PATH = settings.get("core.paths.chunking_input_relpath")


def refresh_legacy_domain_metadata(chunks):
    from agent_banking.chunking.universal.planning.schema import infer_business_metadata

    refreshed = []
    for chunk in chunks:
        metadata = chunk.get("business_metadata")
        if isinstance(metadata, dict) and metadata.get("domain") == "A_Bank":
            inferred = infer_business_metadata(chunk.get("source"))
            updated_meta = {
                **metadata,
                "domain": inferred["domain"],
                "doc_type": inferred["doc_type"],
            }
            chunk = {**chunk, "business_metadata": updated_meta}
        refreshed.append(chunk)
    return refreshed


def unavailable_images(document):
    return [review for review in document.get("docx_image_reviews", []) if _UNAVAILABLE_ISSUES.intersection(review.get("issues", []))]


def publication_matches(current, published):
    from agent_banking.vector_db.qdrant_store import _index_payload

    if len(current) != len(published):
        return False

    def payloads(chunks):
        by_id = {}
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            payload = _index_payload(chunk, chunk_id)
            payload["business_metadata"].pop("publication_scopes", None)
            by_id[chunk_id] = payload
        return by_id

    return payloads(current) == payloads(published)


def _isolated_index_path(index, publications, input_dir):
    from agent_banking.vector_db.qdrant_store import configured_qdrant_path

    target = index.resolve()
    configured = configured_qdrant_path(SimpleNamespace())
    default = settings.path(settings.get("vector_db.qdrant_storage_path")).resolve()
    for protected in (configured, default, publications.resolve(), input_dir):
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise ValueError("Use a separate local index directory outside the active index, source, and publication directories")
    return target


def _verified_publications(publications, input_dir, require_complete, require_docx_images):
    from agent_banking.chunking.run_chunking import load_published_chunks
    from agent_banking.chunking.universal.extraction.sources import discover_documents, source_key
    from agent_banking.chunking.publication_io import file_hash, read_verified_json

    expected = {path.relative_to(input_dir).as_posix() for path in discover_documents(input_dir)}
    prepared = []
    verified = {}
    seen_sources = set()
    image_failures = []
    for manifest in sorted(publications.glob("*/chunking_manifest.json")):
        folder = manifest.parent
        chunks, metadata = load_published_chunks(folder, return_manifest=True)
        records = metadata["records"]
        if len(records) != 1 or records[0]["status"] == "FAILED":
            raise ValueError("Expected one successful document per tuning publication")
        record = records[0]
        source = record["rel_path"]
        identity = source_key(source)
        if identity in seen_sources:
            raise ValueError("Duplicate source in tuning publications: " + source)
        seen_sources.add(identity)
        source_path = (input_dir / source).resolve()
        if source not in expected or not source_path.is_relative_to(input_dir):
            raise ValueError("Published source is outside the current corpus: " + source)
        if not source_path.is_file() or file_hash(source_path) != record["input_sha256"]:
            raise ValueError("Source changed after publication: " + source)

        artifact = read_verified_json(folder / record["artifact_file"], record["artifact_sha256"])
        document = artifact["document"]
        quality = artifact["quality"]
        if unavailable_images(document):
            image_failures.append(source)
        if require_complete and (quality.get("ocr_failed_pages", 0) or quality.get("excel_ocr_unresolved", 0)):
            raise ValueError("Published source has failed or unresolved OCR: " + source)
        if require_docx_images and source_path.suffix.lower() == ".docx" and not record.get("ocr_docx_images"):
            raise ValueError("Published source has not processed its DOCX embedded images: " + source)
        chunks = refresh_legacy_domain_metadata(annotate_page_quality(chunks, document))
        chunks = [chunk for chunk in chunks
                  if chunk.get("business_metadata", {}).get("retrieval", {}).get("role") != _EXCLUDED_ROLE]
        verified[source] = {**record, "quality": quality}
        prepared.append((folder, source, source_path, chunks))

    if not prepared:
        raise ValueError("No source publications were found")
    complete = bool(expected) and verified.keys() == expected
    if require_complete and not complete:
        raise ValueError("Verified publications do not cover the complete current corpus")
    if require_complete and any(not chunks for _, _, _, chunks in prepared):
        raise ValueError("A verified source has no searchable chunks")
    if require_docx_images and image_failures:
        raise ValueError("Some embedded source images still lack usable OCR: " + ", ".join(image_failures))
    return prepared, verified, expected, complete, image_failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publications", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-docx-images", action="store_true")
    args = parser.parse_args()
    from agent_banking.core.document_revisions import archive_document
    from agent_banking.pipeline import BankingRAGPipeline
    from agent_banking.chunking.universal.enrichment.contextual_enricher import enrich_chunks_contextual
    from agent_banking.vector_db.qdrant_store import mark_publication_chunks, publication_scope
    from agent_banking.chunking.publication_io import atomic_json
    from agent_banking.chunking.universal.planning.schema import payload_index_key

    input_dir = settings.path(_CHUNKING_INPUT_PATH).resolve()
    target = _isolated_index_path(args.index, args.publications, input_dir)
    publications, verified, expected_sources, complete, image_failures = _verified_publications(
        args.publications, input_dir, args.require_complete, args.require_docx_images)
    config = SimpleNamespace(ABANK_QDRANT_STORAGE_PATH=str(target), QDRANT_SERVER_URL="", QDRANT_SERVER_API_KEY="")
    pipeline = BankingRAGPipeline(config=config)
    indexed = []
    pending = []
    scopes_to_replace = {}
    active = {}
    try:
        verified_scopes = {publication_scope(folder) for folder, _, _, _ in publications}
        current_by_scope = {scope: [] for scope in verified_scopes}
        for chunk in pipeline.vector_store._bm25_corpus:
            owners = set(chunk.get("business_metadata", {}).get("publication_scopes", ()))
            if args.require_complete and (not owners or owners - verified_scopes):
                raise ValueError("The index contains data owned by other publications; use a fresh isolated index directory")
            for owner in owners & verified_scopes:
                current_by_scope[owner].append(chunk)

        for folder, source, source_path, chunks in publications:
            archive_document(target / "revisions", source_path, verified[source]["input_sha256"])
            chunks = enrich_chunks_contextual(chunks)
            scope = publication_scope(folder)
            chunks = mark_publication_chunks(chunks, scope)
            expected = {chunk["chunk_id"] for chunk in chunks}
            current = [chunk for chunk in current_by_scope[scope] if chunk["chunk_id"] in expected]
            if publication_matches(current, chunks):
                if len(current) < len(current_by_scope[scope]):
                    active[scope] = {payload_index_key(chunk) for chunk in current}
            else:
                pending.extend(chunks)
                scopes_to_replace[scope] = expected
            resolved_folder = folder.resolve()
            try:
                pub_label = resolved_folder.relative_to(PROJECT_ROOT.resolve()).as_posix()
            except ValueError:
                pub_label = str(resolved_folder)
            indexed.append({"sources": [source], "chunks": len(chunks), "publication": pub_label})
        if pending:
            _, keys = pipeline.ingest_chunks(pending, return_index_keys=True)
            matched = {scope: {} for scope in scopes_to_replace}
            for chunk in pipeline.vector_store._bm25_corpus:
                key = payload_index_key(chunk)
                if key not in keys:
                    continue
                for scope in chunk.get("business_metadata", {}).get("publication_scopes", ()):
                    if chunk["chunk_id"] in scopes_to_replace.get(scope, ()):
                        matched[scope][chunk["chunk_id"]] = key
            for scope, expected in scopes_to_replace.items():
                if matched[scope].keys() != expected:
                    raise RuntimeError("Indexing did not persist every replacement chunk; previous data was retained")
                active[scope] = set(matched[scope].values())
        if active:
            pipeline.vector_store.prune_publication_scopes(active)
        indexed_sources = {chunk["source"] for chunk in pipeline.vector_store._bm25_corpus}
        if args.require_complete and indexed_sources != expected_sources:
            raise ValueError("The resulting index does not contain exactly the current source corpus")
        report = {"documents": sum(len(item["sources"]) for item in indexed),
                  "chunks": pipeline.vector_store.count(), "publications": indexed,
                  "complete_source_coverage": complete, "expected_documents": len(expected_sources),
                  "docx_image_ocr_documents": sum(bool(record.get("ocr_docx_images")) for record in verified.values()),
                  "ocr_partial_pages": sum(record.get("quality", {}).get("ocr_partial_pages", 0) for record in verified.values()),
                  "source_hashes": {source: record["input_sha256"] for source, record in sorted(verified.items())}}
        report["ocr_uncertain_passages"] = sum(bool(chunk.get("business_metadata", {}).get("quality", {}).get("ocr_uncertain_pages")
                                                   or chunk.get("business_metadata", {}).get("quality", {}).get("ocr_uncertain_images"))
                                                for chunk in pipeline.vector_store._bm25_corpus)
        report["unavailable_image_documents"] = image_failures
        atomic_json(target / "knowledge_inventory.json", report)
        print("Verified index:", report["documents"], "documents,", report["chunks"], "chunks", flush=True)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
