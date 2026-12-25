"""Write and verify document artifacts and published chunk snapshots."""

import hashlib
import json
from pathlib import Path, PureWindowsPath
import time

from agent_banking.config.settings import settings
from .publication_io import (
    _is_indirection,
    _publication_cleanup_candidates,
    _remove_obsolete_publication_files,
    atomic_bytes,
    atomic_json,
    content_hash,
    file_hash,
    publication_lock,
    read_verified_json,
    report,
)
from .universal.extraction.pdf.page_review import CloudOCRUnavailable
from .universal.extraction.sources import discover_documents, document_source_root
from .universal.extraction.xlsx.package import InvalidWorkbook
from .universal.pipeline import LayoutAwareChunker
from .universal.planning.schema import validate_chunk_sequence
from agent_banking.core.document_revisions import archive_document

_PUB_RULES = settings.get("chunking.rules.publication")
_PIPELINE_CFG = settings.get("chunking.pipeline")

SUCCESS_STATUSES = set(_PUB_RULES["success_statuses"])
ASSET_REFERENCES = tuple(tuple(pair) for pair in _PUB_RULES["asset_references"])
_SCHEMA_VERSION = _PUB_RULES["schema_version"]
_DOCUMENT_ID_HEX_LENGTH = _PUB_RULES["document_id_hex_length"]
_PREFIX_HASH_LENGTH = _PUB_RULES["prefix_hash_length"]
_RETIRED_EXTRACTION_METHODS = tuple(_PUB_RULES["retired_extraction_methods"])
_REQUIRED_PDF_VISUAL_POLICY = _PUB_RULES["required_pdf_visual_policy"]
_MAX_VALIDATION_ISSUES_SHOWN = _PUB_RULES["max_validation_issues_shown"]
_MANIFEST_FILENAME = _PIPELINE_CFG["manifest_filename"]
_LAST_RUN_FILENAME = _PIPELINE_CFG["last_run_filename"]
_AGGREGATE_FILENAME = _PIPELINE_CFG["aggregate_filename"]
_DEFAULT_RETRY_DELAYS = tuple(_PIPELINE_CFG["retry_delays"])
_LOAD_ATTEMPTS = _PIPELINE_CFG["load_attempts"]
_PROFILE = _PIPELINE_CFG["profile"]
_DEFAULT_INPUT_SUBDIR = _PIPELINE_CFG["input_subdir"]
_DEFAULT_OUTPUT_SUBDIR = _PIPELINE_CFG["output_subdir"]
_DIAGNOSTICS_PREFIX = _PIPELINE_CFG["diagnostics_prefix"]
_STATE_TRACKER_FILENAME = _PIPELINE_CFG["state_tracker_filename"]
_QUALITY_METRICS = tuple(_PIPELINE_CFG["quality_metrics"])


def publication_asset_path(output, filename):
    """Resolve an asset reference and ensure it stays within the publication assets directory."""
    root = output.resolve()
    reference = Path(filename)
    windows_reference = PureWindowsPath(filename)
    if reference.is_absolute() or windows_reference.is_absolute():
        # Legacy publications stored absolute paths to their flat asset directory.
        reference = Path("assets") / windows_reference.name
    target = (root / reference).resolve()
    if not target.is_relative_to(root / "assets"):
        raise ValueError("Document asset must be inside the publication assets directory")
    return target


def use_relative_asset_paths(output, chunks, artifact):
    """Rewrite absolute asset paths in chunks and artifacts to publication-relative POSIX paths."""
    root = output.resolve()
    items = list(artifact["document"]["assets"].values())
    items.extend(image for chunk in chunks for image in chunk["images"] if isinstance(image, dict))
    for asset in items:
        for path_key, _ in ASSET_REFERENCES:
            if asset.get(path_key):
                path = Path(asset[path_key])
                if path.is_absolute():
                    path = path.resolve()
                    if not path.is_relative_to(root / "assets"):
                        raise ValueError("Document asset must be inside the publication assets directory")
                    asset[path_key] = path.relative_to(root).as_posix()


def _publication_path(output, filename, directory):
    """Validate and resolve a JSON publication path inside the expected subdirectory."""
    relative = Path(filename)
    if relative.parent != Path(directory) or relative.suffix != ".json":
        raise ValueError("Unexpected chunking publication path: " + str(filename))
    path = output / relative
    if path.resolve().parent != output.resolve() / directory:
        raise ValueError("Chunking publication path leaves its expected directory")
    return path


def _snapshot_records(manifest):
    """Validate manifest document records, uniqueness, statuses, and counts."""
    records = manifest.get("records")
    if not isinstance(records, list) or type(manifest.get("total_files")) is not int or len(records) != manifest["total_files"]:
        raise ValueError("Chunking publication document count mismatch")
    sources = set()
    failed = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid document record in chunking publication")
        source = record.get("rel_path")
        if not isinstance(source, str) or not source.strip() or source in sources:
            raise ValueError("Missing or duplicate source in chunking publication")
        sources.add(source)
        status = record.get("status")
        if status == "FAILED":
            failed += 1
        elif not isinstance(status, str) or status not in SUCCESS_STATUSES:
            raise ValueError("Invalid document status in chunking publication")
    if type(manifest.get("failed_files")) is not int or failed != manifest["failed_files"]:
        raise ValueError("Chunking publication failure count mismatch")
    return records


def _load_snapshot(output, manifest, require_ready):
    """Load and verify a published chunk snapshot against its document artifacts."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != _SCHEMA_VERSION or "active_aggregate_file" not in manifest:
        raise ValueError("Chunking output uses an obsolete publication contract; rerun chunking")
    if type(manifest.get("index_ready")) is not bool or (require_ready and not manifest["index_ready"]):
        raise ValueError("Published chunks are not ready for indexing")
    records = _snapshot_records(manifest)
    try:
        path = _publication_path(output, manifest["active_aggregate_file"], "snapshots")
        digest = manifest["aggregate_sha256"]
        fingerprint = manifest["pipeline_fingerprint"]
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid chunking publication metadata") from error
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("Missing chunking publication fingerprint")
    chunks = read_verified_json(path, digest)
    if not isinstance(chunks, list) or type(manifest.get("total_chunks")) is not int or len(chunks) != manifest["total_chunks"]:
        raise ValueError("Published aggregate count mismatch")
    offset = 0
    for record in records:
        if record["status"] == "FAILED":
            continue
        cached = _read_cached(output, record, record["rel_path"], record.get("input_sha256"), fingerprint)
        if cached is None:
            raise ValueError("Published document artifact failed integrity checks: " + record["rel_path"])
        document_chunks, artifact = cached
        extraction = artifact["document"].get("extraction_method")
        if require_ready and (record["status"] == "MANUALLY_EDITED" or artifact["quality"].get("manually_edited_chunks")
                              or extraction in _RETIRED_EXTRACTION_METHODS):
            raise ValueError("Published document uses a retired content override; rerun chunking: " + record["rel_path"])
        if (require_ready and Path(record["rel_path"]).suffix.lower() == ".pdf"
                and artifact["quality"].get("visual_policy") != _REQUIRED_PDF_VISUAL_POLICY):
            raise ValueError("Published PDF uses a retired extraction policy; rerun chunking: " + record["rel_path"])
        if require_ready and not artifact["quality"].get("index_ready"):
            raise ValueError("Published document is not ready for indexing: " + record["rel_path"])
        if chunks[offset:offset + len(document_chunks)] != document_chunks:
            raise ValueError("Published aggregate disagrees with its document artifacts")
        offset += len(document_chunks)
    if offset != len(chunks):
        raise ValueError("Published aggregate contains unaccounted document chunks")
    identifiers = [chunk["chunk_id"] for chunk in chunks]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Published aggregate contains duplicate chunk IDs")
    return chunks


def _validate_document(output, chunks, artifact, source, digest, fingerprint):
    """Verify document identity, chunk sequence, parent links, and asset hashes."""
    if not isinstance(artifact, dict):
        raise ValueError("Missing document validation artifact")
    document = artifact["document"]
    if document["source"] != source or document["document_version"] != digest:
        raise ValueError("Document identity or version does not match the input")
    document_id = hashlib.sha256(source.encode("utf-8")).hexdigest()[:_DOCUMENT_ID_HEX_LENGTH]
    if document["document_id"] != document_id or artifact["pipeline_fingerprint"] != fingerprint:
        raise ValueError("Document artifact does not match this pipeline run")
    if not isinstance(artifact.get("quality"), dict) or type(artifact["quality"].get("index_ready")) is not bool:
        raise ValueError("Document artifact is missing its index readiness result")
    valid, issues = validate_chunk_sequence(chunks)
    if not valid:
        raise ValueError("Invalid chunk sequence: " + "; ".join(issues[:_MAX_VALIDATION_ISSUES_SHOWN]))
    for chunk in chunks:
        metadata = chunk["business_metadata"]
        if (chunk["source"] != source or metadata.get("document_id") != document_id
                or metadata.get("document_version") != digest or metadata.get("pipeline_fingerprint") != fingerprint
                or chunk["parent_id"] not in artifact["parents"]):
            raise ValueError("Chunk identity, parent or pipeline fingerprint does not match the document")
        if metadata.get("policy_revision") != document.get("policy_revision"):
            raise ValueError("Chunk policy revision does not match the document")
    for asset in document["assets"].values():
        for path_key, hash_key in ASSET_REFERENCES:
            if path_key == "visual_path" and not asset.get(path_key):
                continue
            asset_path = publication_asset_path(output, asset[path_key])
            if file_hash(asset_path) != asset[hash_key]:
                raise ValueError("Document asset failed integrity checks")


def _read_cached(output, record, source, digest, fingerprint):
    """Load cached chunks and artifact for a source if checksums and metadata still match."""
    if (not isinstance(record, dict) or not isinstance(digest, str) or not digest
            or record.get("input_sha256") != digest or record.get("pipeline_fingerprint") != fingerprint):
        return None
    try:
        chunk_path = _publication_path(output, record["output_file"], "chunks_per_file")
        artifact_path = _publication_path(output, record["artifact_file"], "artifacts")
        chunks = read_verified_json(chunk_path, record["output_sha256"])
        artifact = read_verified_json(artifact_path, record["artifact_sha256"])
        _validate_document(output, chunks, artifact, source, digest, fingerprint)
        if record.get("policy_revision") != artifact["document"].get("policy_revision"):
            return None
        if type(record.get("chunk_count")) is not int or len(chunks) != record["chunk_count"]:
            return None
        return chunks, artifact
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _publish_document_files(output, chunks, artifact, digest, fingerprint):
    """Atomically write per-document chunk and artifact files and return their manifest record."""
    n = _PREFIX_HASH_LENGTH
    prefix = artifact["document"]["document_id"] + "_" + digest[:n] + "_" + fingerprint[:n]
    chunk_file = Path("chunks_per_file") / (prefix + "_" + content_hash(chunks)[:n] + ".json")
    artifact_file = Path("artifacts") / (prefix + "_" + content_hash(artifact)[:n] + ".json")
    for path, value in ((chunk_file, chunks), (artifact_file, artifact)):
        atomic_json(_publication_path(output, path, path.parent.name), value)
    record = {"input_sha256": digest, "pipeline_fingerprint": fingerprint,
              "output_file": chunk_file.as_posix(), "artifact_file": artifact_file.as_posix(),
              "output_sha256": file_hash(output / chunk_file),
              "artifact_sha256": file_hash(output / artifact_file), "chunk_count": len(chunks)}
    if "policy_revision" in artifact["document"]:
        record["policy_revision"] = artifact["document"]["policy_revision"]
    return record


def publish_snapshot(output, chunks, manifest, aliases):
    """Write an immutable aggregate snapshot, per-document aliases, and publication manifests."""
    aggregate = json.dumps(chunks, ensure_ascii=False, indent=2).encode("utf-8")
    digest = hashlib.sha256(aggregate).hexdigest()
    snapshot = Path("snapshots") / (digest + ".json")
    snapshot_file = _publication_path(output, snapshot, "snapshots")
    if not snapshot_file.is_file() or file_hash(snapshot_file) != digest:
        atomic_bytes(snapshot_file, aggregate)
    manifest["active_aggregate_file"] = snapshot.as_posix()
    manifest["aggregate_sha256"] = digest
    atomic_bytes(output / _AGGREGATE_FILENAME, aggregate)
    for document_id, document_chunks in aliases.items():
        atomic_json(output / (document_id + ".json"), document_chunks)
    # The manifest commits a snapshot only after its artifacts exist.
    atomic_json(output / _MANIFEST_FILENAME, manifest)
    atomic_json(output / _LAST_RUN_FILENAME, manifest)
    return snapshot


def load_published_chunks(output_dir, require_ready=True, *, return_manifest=False):
    """Load and verify published chunks, retrying if a newer manifest replaces the snapshot."""
    output = Path(output_dir)
    manifest_path = output / _MANIFEST_FILENAME
    manifest_bytes = manifest_path.read_bytes()
    for attempt in range(_LOAD_ATTEMPTS):
        manifest = json.loads(manifest_bytes)
        try:
            chunks = _load_snapshot(output, manifest, require_ready)
        except (OSError, ValueError):
            latest = manifest_path.read_bytes()
            if attempt == _LOAD_ATTEMPTS - 1 or manifest_bytes == latest:
                raise
            # A successful clean run may have collected files from this earlier manifest.
            manifest_bytes = latest
        else:
            if return_manifest:
                return chunks, manifest
            return chunks


def run_auto_chunking(input_dir=None, output_dir=None, force=False, max_files=None, *,
                      require_ready=None, clean_output=False,
                      retry_delays=None, **chunker_options):
    """Acquire the publication lock and run incremental or clean document chunking."""
    chunking_cfg = settings.section("chunking")
    if retry_delays is None:
        retry_delays = _DEFAULT_RETRY_DELAYS
    config = chunker_options.get("config")
    for option, cfg_attr, cfg_key in (
        ("target_chunk_tokens", "CHUNK_SIZE_TOKENS", "chunk_size_tokens"),
        ("max_chunk_tokens", "CHUNK_MAX_TOKENS", "chunk_max_tokens"),
        ("min_chunk_tokens", "CHUNK_MIN_TOKENS", "chunk_min_tokens"),
        ("table_rows_per_chunk", "TABLE_ROWS_PER_CHUNK", "table_rows_per_chunk"),
        ("search_language", "CHUNK_SEARCH_LANGUAGE", "search_language"),
    ):
        if option not in chunker_options:
            chunker_options[option] = getattr(config, cfg_attr, chunking_cfg[cfg_key])
    output = Path(output_dir or Path(__file__).resolve().parent / _DEFAULT_OUTPUT_SUBDIR)
    if max_files is not None:
        if type(max_files) is not int or max_files < 0:
            raise ValueError("max_files must be a nonnegative integer")
        output = output / "diagnostics" / (_DIAGNOSTICS_PREFIX + str(max_files))
    if clean_output and (output.exists() or output.is_symlink()) and _is_indirection(output.lstat()):
        raise ValueError("Refusing to clean an output directory link or junction")
    with publication_lock(output):
        return _run_auto_chunking(input_dir, output, force, max_files,
                                  require_ready=require_ready, clean_output=clean_output,
                                  retry_delays=retry_delays, **chunker_options)


def _run_auto_chunking(input_dir=None, output_dir=None, force=False, max_files=None, *,
                       require_ready=None, clean_output=False,
                       retry_delays=None, excel_metadata_path=None, policy_metadata_path=None, **chunker_options):
    """Discover, chunk, validate, retry, and publish documents under an active writer lock."""
    from .policy_revision import (
        attach_policy_revision,
        is_policy_source,
        read_policy_history,
        read_policy_metadata,
    )

    if retry_delays is None:
        retry_delays = _DEFAULT_RETRY_DELAYS
    module = Path(__file__).resolve().parent
    incoming = Path(input_dir or module / _DEFAULT_INPUT_SUBDIR).resolve()
    output = Path(output_dir or module / _DEFAULT_OUTPUT_SUBDIR)
    if not incoming.is_dir():
        raise FileNotFoundError("Input directory not found: " + str(incoming))
    source_root = document_source_root(incoming, getattr(chunker_options.get("config"), "CHUNKING_INPUT_DIR", module / _DEFAULT_INPUT_SUBDIR))
    excluded_paths = set()
    policy_metadata = {}
    if policy_metadata_path is not None:
        metadata_path = Path(policy_metadata_path).resolve()
        excluded_paths.add(metadata_path)
        policy_metadata = read_policy_metadata(metadata_path)
    if excel_metadata_path is not None:
        if "excel_metadata" in chunker_options:
            raise ValueError("Specify either Excel metadata or an Excel metadata file")
        metadata_path = Path(excel_metadata_path).resolve()
        excluded_paths.add(metadata_path)
        chunker_options["excel_metadata"] = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    discovered = discover_documents(incoming, reject_unsupported=True, excluded_paths=excluded_paths)
    files = {path.relative_to(source_root).as_posix(): path for path in discovered}
    active_sources = set(files)
    unknown_sources = policy_metadata.keys() - active_sources
    if unknown_sources:
        raise ValueError("Policy metadata refers to unknown source paths: " + ", ".join(sorted(unknown_sources)))
    output.mkdir(parents=True, exist_ok=True)
    policy_history = read_policy_history(output / _MANIFEST_FILENAME, _SCHEMA_VERSION)
    previous_files = set()
    if clean_output:
        if incoming.resolve().is_relative_to(output.resolve()):
            raise ValueError("Input must be outside the output directory when using clean_output")
        cleanup_root, previous_files = _publication_cleanup_candidates(output)
        force = True
    if max_files is not None:
        files = {path.relative_to(source_root).as_posix(): path for path in discovered[:max_files]}
    state_path = output / _STATE_TRACKER_FILENAME
    records = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("schema_version") == _SCHEMA_VERSION:
                records = {name: value for name, value in state.get("records", {}).items() if name in active_sources}
        except (OSError, ValueError, TypeError, AttributeError):
            records = {}
    started = time.perf_counter()
    all_chunks = []
    completed = {}
    errors = {}
    cloud_failures = set()
    aliases = {}
    refreshed = set()
    active_asset_paths = set()
    with LayoutAwareChunker(asset_dir=output / "assets", **chunker_options) as chunker:
        fingerprint = chunker.fingerprint()
        if require_ready is None:
            require_ready = True
        permanent_failures = set()

        def process(source, path, attempt):
            """Chunk or reuse cached artifacts for one source document and record its outcome."""
            beginning = time.perf_counter()
            try:
                digest = file_hash(path)
                declaration = policy_metadata.get(source, {})
                if declaration and declaration["document_version"] != digest:
                    permanent_failures.add(source)
                    raise ValueError(f"Policy metadata document_version does not match the contents of {source}")
                record = records.get(source, {})
                if force and source not in refreshed:
                    cached = None
                else:
                    cached = _read_cached(output, record, source, digest, fingerprint)
                if cached is not None and any(image.get("status") in {"partial", "ocr_unavailable"}
                                              for image in cached[1]["document"].get("excel_ocr", ())):
                    cached = None
                if cached is not None:
                    chunks, artifact = cached
                    status = "SKIPPED_ALREADY_PROCESSED"
                else:
                    chunks = chunker.chunk_file(path, source_name=source)
                    artifact = chunker.last_artifact
                    use_relative_asset_paths(output, chunks, artifact)
                    _validate_document(output, chunks, artifact, source, digest, fingerprint)
                    status = "SUCCESS"
                if require_ready and not artifact["quality"].get("index_ready"):
                    raise ValueError("Document has unresolved interpretation; index publication refused")
                archive_document(output / "revisions", path, digest)
                revision = None
                revision_changed = False
                if is_policy_source(source):
                    old_revision = artifact["document"].get("policy_revision")
                    try:
                        revision = attach_policy_revision(
                            artifact["document"], chunks, policy_history.get(source, {}).get(digest), declaration,
                        )
                    except ValueError:
                        permanent_failures.add(source)
                        raise
                    revision_changed = revision != old_revision
                if cached is None or revision_changed:
                    records[source] = _publish_document_files(output, chunks, artifact, digest, fingerprint)
                    atomic_json(state_path, {"schema_version": _SCHEMA_VERSION, "records": records})
                    refreshed.add(source)
                for asset in artifact["document"]["assets"].values():
                    active_asset_paths.add(publication_asset_path(output, asset["path"]))
                    if asset.get("visual_path"):
                        active_asset_paths.add(publication_asset_path(output, asset["visual_path"]))
                aliases[artifact["document"]["document_id"]] = chunks
                completed[source] = (chunks, {
                    "file_name": path.name, "rel_path": source, "input_rel_path": path.relative_to(incoming).as_posix(),
                    "status": status, "attempts": attempt, "quality": artifact["quality"],
                    "duration_sec": round(time.perf_counter() - beginning, 3),
                    "ocr_docx_images": bool(chunker_options.get("ocr_docx_images")),
                    "include_hidden_sheets": bool(chunker_options.get("include_hidden_sheets")),
                    **records[source],
                })
                if revision is not None:
                    policy_history.setdefault(source, {})[digest] = revision
                errors.pop(source, None)
                detail = ""
                quality = artifact["quality"]
                if quality.get("source_pages"):
                    processed = quality.get("ocr_pages_processed", 0)
                    partial = quality.get("ocr_partial_pages", 0)
                    failed = quality.get("ocr_failed_pages", 0)
                    detail = f" (cloud OCR: {processed}/{quality['source_pages']} pages, {partial} partial, {failed} failed)"
                report(status + ": " + source + " -> " + str(len(chunks)) + " chunks" + detail)
            except Exception as error:
                if isinstance(error, CloudOCRUnavailable):
                    cloud_failures.add(source)
                if isinstance(error, InvalidWorkbook):
                    permanent_failures.add(source)
                errors[source] = {"file_name": path.name, "rel_path": source, "input_rel_path": path.relative_to(incoming).as_posix(),
                                  "status": "FAILED", "attempts": attempt,
                                  "error_type": type(error).__name__, "error": str(error), "chunk_count": 0}
                ocr_statistics = getattr(error, "pdf_ocr_statistics", None)
                if ocr_statistics is not None:
                    errors[source]["quality"] = ocr_statistics
                excel_issues = getattr(error, "excel_issues", None)
                if excel_issues is not None:
                    errors[source]["quality"] = {"excel_issues": len(excel_issues), "excel_issues_detail": excel_issues}
                page = getattr(error, "pdf_page_number", None)
                location = ""
                if page is not None:
                    errors[source]["failed_pdf_page"] = page
                    location = f", page {page}"
                render_sha = getattr(error, "pdf_render_sha256", None)
                if render_sha is not None:
                    errors[source]["failed_pdf_render_sha256"] = render_sha
                report(f"ATTEMPT {attempt} FAILED: {source} ({type(error).__name__}{location})")

        for source, path in files.items():
            process(source, path, 1)
        for attempt, delay in enumerate(retry_delays, 2):
            retry_sources = errors.keys() - cloud_failures - permanent_failures
            if not retry_sources:
                break
            report(f"Retrying {len(retry_sources)} failed document(s) in {delay}s (attempt {attempt})")
            time.sleep(delay)
            for source in files:
                if source in retry_sources:
                    process(source, files[source], attempt)
        manifests = []
        for source in files:
            if source in completed:
                chunks, record = completed[source]
                all_chunks.extend(chunks)
                manifests.append(record)
            else:
                manifests.append(errors[source])
        ids = [chunk["chunk_id"] for chunk in all_chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("Cross-document chunk ID collision; index publication refused")
        manifest = {"module": "chunking", "schema_version": _SCHEMA_VERSION, "pipeline_fingerprint": fingerprint,
                    "profile": _PROFILE, "total_files": len(files), "failed_files": len(errors),
                    "skipped_files": sum(item["status"] == "SKIPPED_ALREADY_PROCESSED" for item in manifests),
                    "new_files": sum(item["status"] == "SUCCESS" for item in manifests),
                    "total_chunks": len(all_chunks), "total_elapsed_sec": round(time.perf_counter() - started, 3),
                    "index_ready": (not files or bool(completed))
                    and all(record["quality"]["index_ready"] for _, record in completed.values()),
                    "records": manifests}
        if policy_history:
            manifest["policy_revision_history"] = policy_history
        for metric in (*_QUALITY_METRICS, "excel_formula_cells_skipped", "excel_sheets", "excel_tables",
                       "excel_ocr_images", "excel_ocr_unresolved", "excel_issues"):
            manifest[metric] = sum(item.get("quality", {}).get(metric, 0) for item in manifests)
        atomic_json(state_path, {"schema_version": _SCHEMA_VERSION, "records": records})
        if errors and not completed:
            atomic_json(output / _LAST_RUN_FILENAME, manifest)
            raise RuntimeError("Chunking failed for every document; previous publication retained")
        snapshot = publish_snapshot(output, all_chunks, manifest, aliases)
        if clean_output and not errors:
            active_files = {cleanup_root / snapshot, *active_asset_paths}
            active_files.update(cleanup_root / (identifier + ".json") for identifier in aliases)
            for record in manifests:
                for key in ("output_file", "artifact_file"):
                    active_files.add(cleanup_root / record[key])
            _remove_obsolete_publication_files(cleanup_root, previous_files, active_files)
        if errors:
            report(f"Published {len(completed)} document(s). {len(errors)} failed after all attempts.")
    return all_chunks
