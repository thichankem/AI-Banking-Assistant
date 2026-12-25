"""Build and index verified knowledge publications into an isolated Qdrant store."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from agent_banking.chunking.universal.enrichment.review import annotate_page_quality
from agent_banking.config.settings import settings

_KB_CFG = settings.get("core.knowledge_build")
_UNAVAILABLE_ISSUES = set(_KB_CFG["unavailable_image_issues"])
_EXCLUDED_ROLE = str(_KB_CFG["excluded_retrieval_role"])
PROJECT_ROOT = settings.ROOT_DIR
_CHUNKING_INPUT_PATH = settings.get("core.paths.chunking_input_relpath")


def refresh_legacy_domain_metadata(chunks):
    """Re-infer domain and doc_type metadata for legacy A_Bank chunks."""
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
    """Return DOCX image review entries flagged with unavailable-image issues."""
    return [
        review for review in document.get("docx_image_reviews", [])
        if _UNAVAILABLE_ISSUES.intersection(review.get("issues", []))
    ]


def publication_matches(current, published):
    """Compare current and published chunks by index payload ignoring publication scopes."""
    from agent_banking.vector_db.qdrant_store import _index_payload

    if len(current) != len(published):
        return False

    def payloads(chunks):
        """Map each chunk ID to its normalized index payload without publication scopes."""
        by_id = {}
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            payload = _index_payload(chunk, chunk_id)
            payload["business_metadata"].pop("publication_scopes", None)
            by_id[chunk_id] = payload
        return by_id

    return payloads(current) == payloads(published)


def _isolated_index_path(index, publications, input_dir):
    """Validate that the target index path is separate from active, source, and publication dirs."""
    from agent_banking.vector_db.qdrant_store import configured_qdrant_path

    target = index.resolve()
    configured = configured_qdrant_path(SimpleNamespace())
    default = settings.path(settings.get("vector_db.qdrant_storage_path")).resolve()
    for protected in (configured, default, publications.resolve(), input_dir):
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise ValueError("Use a separate local index directory outside the active index, source, and publication directories")
    return target


def _verified_publications(publications, input_dir, require_complete, require_docx_images):
    """Validate manifests, source hashes, and OCR readiness, then load publication chunks."""
    from agent_banking.chunking.publication import load_published_chunks
    from agent_banking.chunking.publication_io import file_hash, read_verified_json
    from agent_banking.chunking.universal.extraction.sources import discover_documents, source_key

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
        chunks = [
            chunk for chunk in chunks
            if chunk.get("business_metadata", {}).get("retrieval", {}).get("role") != _EXCLUDED_ROLE
        ]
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


def build_document(path, output, ocr_docx_images=False, recheck_partial=False, include_hidden_sheets=False):
    """Build or reuse a locked, verified publication for one source document."""
    from agent_banking.chunking.publication_io import publication_lock

    started = time.perf_counter()
    result = {"source": path.name, "status": "ERROR"}
    try:
        chunking_input_dir = settings.path(_CHUNKING_INPUT_PATH).resolve()
        source = path.resolve().relative_to(chunking_input_dir).as_posix()
        prefix_len = int(_KB_CFG["folder_hash_prefix_len"])
        folder = output.resolve() / sha256(source.encode("utf-8")).hexdigest()[:prefix_len]
        result.update(source=source, publication=str(folder))
        if folder.resolve() != folder:
            raise ValueError("Document publication folder points outside its expected directory")
        with publication_lock(folder):
            return _build_document(
                path, folder, result, started, ocr_docx_images, recheck_partial, include_hidden_sheets
            )
    except Exception as error:
        result.update(error_type=type(error).__name__, error=settings.mask_text(error))
    result["seconds"] = round(time.perf_counter() - started, 2)
    return result


def _build_document(path, folder, result, started, ocr_docx_images, recheck_partial, include_hidden_sheets):
    """Run chunking, caching, revision archiving, validation, and snapshot publishing for one document."""
    from agent_banking.chunking.policy_revision import attach_policy_revision, read_policy_history
    from agent_banking.chunking.publication import (
        _publish_document_files, _validate_document, publish_snapshot, use_relative_asset_paths,
    )
    from agent_banking.chunking.publication import load_published_chunks
    from agent_banking.chunking.publication_io import file_hash, read_verified_json
    from agent_banking.chunking.universal.extraction.pdf.extractor import PartialOCRNotImproved
    from agent_banking.chunking.universal.pipeline import LayoutAwareChunker
    from agent_banking.core.document_revisions import archive_document

    source = result["source"]
    digest = file_hash(path)
    manifest_path = folder / "chunking_manifest.json"
    previous_partial = 0
    review_page_indexes = None
    cached = None
    try:
        if manifest_path.exists():
            chunks, manifest = load_published_chunks(folder, return_manifest=True)
            if len(manifest["records"]) != 1 or manifest["records"][0]["rel_path"] != source:
                raise ValueError("Existing publication belongs to a different source")
            record = manifest["records"][0]
            if (record["status"] != "FAILED" and record["input_sha256"] == digest
                    and bool(record.get("ocr_docx_images")) == ocr_docx_images
                    and bool(record.get("include_hidden_sheets")) == include_hidden_sheets):
                previous = read_verified_json(folder / record["artifact_file"], record["artifact_sha256"])
                quality = previous["quality"]
                usable = not (
                    quality.get("ocr_failed_pages", 0)
                    or quality.get("excel_ocr_unresolved", 0)
                    or unavailable_images(previous["document"])
                )
                if usable:
                    cached = (record, len(chunks))
                    if recheck_partial:
                        previous_partial = quality.get("ocr_partial_pages", 0)
                        if previous_partial:
                            review_page_indexes = {
                                review["page_index"] for review in previous["document"]["page_reviews"]
                                if review.get("incomplete")
                            }
        chunker_options = {}
        if recheck_partial:
            chunker_options = {"workers": 1}
        with LayoutAwareChunker(
            asset_dir=folder / "assets",
            ocr_docx_images=ocr_docx_images,
            review_incomplete_pdf=recheck_partial,
            previous_partial_pdf_pages=previous_partial,
            review_pdf_page_indexes=review_page_indexes,
            include_hidden_sheets=include_hidden_sheets,
            **chunker_options,
        ) as chunker:
            fingerprint = chunker.fingerprint()
            if cached and not previous_partial:
                record, cached_chunks = cached
                if record["pipeline_fingerprint"] == fingerprint:
                    archive_document(folder / "revisions", path, digest)
                    return {**result, "status": "CACHED", "chunks": cached_chunks, "seconds": 0}
            chunks = chunker.chunk_file(path, source_name=source)
            artifact = chunker.last_artifact
            if previous_partial and (
                not artifact["quality"].get("index_ready")
                or artifact["quality"].get("ocr_failed_pages", 0)
                or artifact["quality"].get("ocr_partial_pages", 0) >= previous_partial
            ):
                return {
                    **result,
                    "status": "RETAINED",
                    "chunks": cached[1],
                    "ocr_partial_pages": previous_partial,
                    "seconds": round(time.perf_counter() - started, 2),
                }
            use_relative_asset_paths(folder, chunks, artifact)
            history = read_policy_history(manifest_path, "2.0")
            revision = attach_policy_revision(artifact["document"], chunks, history.get(source, {}).get(digest))
            if revision is not None:
                history.setdefault(source, {})[digest] = revision
            _validate_document(folder, chunks, artifact, source, digest, fingerprint)
            if not artifact["quality"].get("index_ready"):
                raise ValueError("Document interpretation is unresolved")
            if (artifact["quality"].get("ocr_failed_pages", 0)
                    or artifact["quality"].get("excel_ocr_unresolved", 0)
                    or unavailable_images(artifact["document"])):
                raise ValueError("Some source pixels still have no usable cloud transcription")
            archive_document(folder / "revisions", path, digest)
            record = _publish_document_files(folder, chunks, artifact, digest, fingerprint)
            record.update(
                file_name=path.name,
                rel_path=source,
                status="SUCCESS",
                quality=artifact["quality"],
                ocr_docx_images=ocr_docx_images,
                include_hidden_sheets=include_hidden_sheets,
            )
            manifest = {
                "module": "chunking",
                "schema_version": "2.0",
                "pipeline_fingerprint": fingerprint,
                "profile": "accuracy",
                "total_files": 1,
                "failed_files": 0,
                "skipped_files": 0,
                "new_files": 1,
                "total_chunks": len(chunks),
                "index_ready": True,
                "records": [record],
            }
            if history:
                manifest["policy_revision_history"] = history
            publish_snapshot(folder, chunks, manifest, {artifact["document"]["document_id"]: chunks})
            result.update(status="SUCCESS", chunks=len(chunks), quality=artifact["quality"])
    except PartialOCRNotImproved:
        if not previous_partial:
            raise
        result.update(status="RETAINED", chunks=cached[1], ocr_partial_pages=previous_partial)
    result["seconds"] = round(time.perf_counter() - started, 2)
    return result


def index_publications(publications: Path, index: Path, require_complete: bool = False, require_docx_images: bool = False):
    """Incrementally index verified publications into an isolated Qdrant store and write inventory."""
    from agent_banking.chunking.publication_io import atomic_json
    from agent_banking.chunking.universal.enrichment.contextual_enricher import enrich_chunks_contextual
    from agent_banking.chunking.universal.planning.schema import payload_index_key
    from agent_banking.core.document_revisions import archive_document
    from agent_banking.pipeline import BankingRAGPipeline
    from agent_banking.vector_db.qdrant_store import mark_publication_chunks, publication_scope

    input_dir = settings.path(_CHUNKING_INPUT_PATH).resolve()
    target = _isolated_index_path(index, publications, input_dir)
    publications_list, verified, expected_sources, complete, image_failures = _verified_publications(
        publications, input_dir, require_complete, require_docx_images
    )
    config = SimpleNamespace(ABANK_QDRANT_STORAGE_PATH=str(target), QDRANT_SERVER_URL="", QDRANT_SERVER_API_KEY="")
    pipeline = BankingRAGPipeline(config=config)
    indexed = []
    pending = []
    scopes_to_replace = {}
    active = {}
    try:
        verified_scopes = {publication_scope(folder) for folder, _, _, _ in publications_list}
        current_by_scope = {scope: [] for scope in verified_scopes}
        for chunk in pipeline.vector_store._bm25_corpus:
            owners = set(chunk.get("business_metadata", {}).get("publication_scopes", ()))
            if require_complete and (not owners or owners - verified_scopes):
                raise ValueError("The index contains data owned by other publications; use a fresh isolated index directory")
            for owner in owners & verified_scopes:
                current_by_scope[owner].append(chunk)

        for folder, source, source_path, chunks in publications_list:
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
        if require_complete and indexed_sources != expected_sources:
            raise ValueError("The resulting index does not contain exactly the current source corpus")
        report = {
            "documents": sum(len(item["sources"]) for item in indexed),
            "chunks": pipeline.vector_store.count(),
            "publications": indexed,
            "complete_source_coverage": complete,
            "expected_documents": len(expected_sources),
            "docx_image_ocr_documents": sum(bool(record.get("ocr_docx_images")) for record in verified.values()),
            "ocr_partial_pages": sum(record.get("quality", {}).get("ocr_partial_pages", 0) for record in verified.values()),
            "source_hashes": {source: record["input_sha256"] for source, record in sorted(verified.items())},
            "ocr_uncertain_passages": sum(
                bool(chunk.get("business_metadata", {}).get("quality", {}).get("ocr_uncertain_pages")
                     or chunk.get("business_metadata", {}).get("quality", {}).get("ocr_uncertain_images"))
                for chunk in pipeline.vector_store._bm25_corpus
            ),
            "unavailable_image_documents": image_failures,
        }
        atomic_json(target / "knowledge_inventory.json", report)
        print("Verified index:", report["documents"], "documents,", report["chunks"], "chunks", flush=True)
        return report
    finally:
        pipeline.close()


def _run_build(args):
    """Execute parallel publication builds for matched or partial source documents."""
    from agent_banking.chunking.universal.extraction.sources import discover_documents

    chunking_input_dir = settings.path(_CHUNKING_INPUT_PATH).resolve()
    files = discover_documents(chunking_input_dir, extensions=args.extensions)
    if args.names:
        files = [path for path in files if any(path.name.startswith(name) for name in args.names)]
    if args.only_partial:
        args.recheck_partial = True
        partial_sources = set()
        for manifest in args.output.glob("*/chunking_manifest.json"):
            for record in json.loads(manifest.read_bytes())["records"]:
                if record.get("quality", {}).get("ocr_partial_pages", 0):
                    partial_sources.add(record["rel_path"])
        files = [path for path in files if path.resolve().relative_to(chunking_input_dir).as_posix() in partial_sources]
    elif not files:
        raise SystemExit("No source documents match the requested input")
    files.sort(key=lambda path: path.stat().st_size)
    args.output.mkdir(parents=True, exist_ok=True)
    print("Building", len(files), "source publications", flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                build_document, path, args.output.resolve(), args.ocr_docx_images,
                args.recheck_partial, args.include_hidden_sheets,
            )
            for path in files
        ]
        for future in as_completed(futures):
            record = future.result()
            if record["status"] == "ERROR":
                failures += 1
            with (args.output / "build_results.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            print(record["source"], record["status"], record["seconds"], record.get("error_type", ""), flush=True)
    if failures:
        raise SystemExit(1)


def main():
    """Parse CLI arguments and run either publication building or Qdrant indexing."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_p = subparsers.add_parser("build", help="Build verified source publications")
    build_p.add_argument("--output", type=Path, required=True)
    build_p.add_argument("--workers", type=int, default=int(_KB_CFG["default_workers"]))
    build_p.add_argument("--names", nargs="*")
    build_p.add_argument("--extensions", nargs="*", default=[*_KB_CFG["default_extensions"], ".xlsx"])
    build_p.add_argument("--ocr-docx-images", action="store_true")
    build_p.add_argument("--include-hidden-sheets", action="store_true")
    build_p.add_argument("--recheck-partial", action="store_true")
    build_p.add_argument("--only-partial", action="store_true")

    index_p = subparsers.add_parser("index", help="Index verified publications into Qdrant")
    index_p.add_argument("--publications", type=Path, required=True)
    index_p.add_argument("--index", type=Path, required=True)
    index_p.add_argument("--require-complete", action="store_true")
    index_p.add_argument("--require-docx-images", action="store_true")

    args = parser.parse_args()
    if args.command == "build":
        _run_build(args)
    else:
        index_publications(args.publications, args.index, args.require_complete, args.require_docx_images)


if __name__ == "__main__":
    main()
