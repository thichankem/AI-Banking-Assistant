"""Auto Embedding Node with Deduplication."""

import argparse
import sys
import json
import time
from pathlib import Path
from types import SimpleNamespace

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from agent_banking.config.settings import settings
from agent_banking.embedding.embedder import BankingEmbedder
from agent_banking.state_tracker import StateTracker
from agent_banking.chunking.universal.planning.schema import (
    PROHIBITED_BANKING_TERMS,
    REQUIRED_UNIVERSAL_SCHEMA_KEYS,
    normalize_chunk_type,
    link_chunk_sequence,
    infer_business_metadata,
    require_index_ready,
)

PROJECT_ROOT = settings.ROOT_DIR
_EMB_CFG = settings.section("embedding")


def Config():
    return SimpleNamespace(
        BATCH_SIZE=int(_EMB_CFG["batch_size"]),
        EMBEDDING_INPUT_DIR=str(_EMB_CFG["input_dir"]),
        EMBEDDING_OUTPUT_DIR=str(_EMB_CFG["output_dir"]),
        EMBEDDING_DIM=int(settings.env("EMBEDDING_DIM") or _EMB_CFG["embedding_dim"]),
        EMBEDDING_MODEL_1024=settings.env("EMBEDDING_MODEL"),
        EMBEDDING_URL=settings.env("EMBEDDING_URL") or (settings.env("BASE_URL").rstrip("/") + "/embeddings"),
        STORAGE_DIR=settings.path(settings.get("core.paths.storage_relpath")),
    )


def normalize_universal_chunk(chunk, vector=None):
    """
    Normalize chunk to the exact 13 fields of the Target Universal Schema (R3) + trường 'vector' (nếu có).
    Loại bỏ hoàn toàn các trường legacy (stats, location, element_ids, word_count, token_count, doc_name...).
    Bảo toàn 100% nội dung gốc của chunk['content'].
    """
    c_id = chunk.get("chunk_id")
    if not c_id:
        c_id = ""
    else:
        c_id = str(c_id).strip()

    p_id = chunk.get("parent_id")
    if not p_id:
        p_id = ""
    else:
        p_id = str(p_id).strip()

    source = chunk.get("source")
    if not source:
        source = chunk.get("doc_name")
    if not source:
        source = str(_EMB_CFG["default_source_name"])
    else:
        # Published snapshots use the exact source name for indexing ownership.
        metadata = chunk.get("business_metadata")
        if isinstance(metadata, dict) and metadata.get("pipeline_fingerprint"):
            source = str(source)
        else:
            source = str(source).strip()

    raw_c_type = chunk.get("chunk_type")
    c_type = normalize_chunk_type(raw_c_type)
    images_list = chunk.get("images")
    if images_list is None:
        images_list = []
    elif not isinstance(images_list, list):
        images_list = []

    if c_type == "text":
        if len(images_list) > 0:
            c_type = "multimodal"

    breadcrumb = chunk.get("breadcrumb")
    if breadcrumb is None:
        breadcrumb = ""
    else:
        breadcrumb = str(breadcrumb).strip()

    sec_title = chunk.get("section_title")
    if sec_title is None:
        sec_title = ""
    else:
        sec_title = str(sec_title).strip()

    content = chunk.get("content")
    if content is None:
        content = chunk.get("original_text")
    if content is None:
        content = ""
    else:
        content = str(content)

    parent_content = chunk.get("parent_content")
    if parent_content is None:
        parent_content = ""
    else:
        parent_content = str(parent_content)

    b_meta = chunk.get("business_metadata")
    if isinstance(b_meta, dict) and b_meta.get("schema_version") == "2.0":
        # Provenance, readiness and the measured passage contract are required
        # indexing data. Legacy domain cleanup must never discard them.
        business_metadata = dict(b_meta)
    elif isinstance(b_meta, dict) and "domain" in b_meta:
        has_prohibited = False
        for k, v in b_meta.items():
            k_lower = str(k).lower()
            v_lower = str(v).lower()
            for term in PROHIBITED_BANKING_TERMS:
                if term in k_lower or term in v_lower:
                    has_prohibited = True
                    break
            if has_prohibited:
                break
        if has_prohibited:
            business_metadata = infer_business_metadata(source)
        else:
            business_metadata = dict(b_meta)
    else:
        business_metadata = infer_business_metadata(source)

    prev_id = chunk.get("prev_chunk_id")
    if prev_id is None:
        prev_id = ""
    else:
        prev_id = str(prev_id).strip()

    next_id = chunk.get("next_chunk_id")
    if next_id is None:
        next_id = ""
    else:
        next_id = str(next_id).strip()

    table_data = chunk.get("table_data")
    if not isinstance(table_data, (dict, list)):
        table_data = None

    normalized = {
        "chunk_id": c_id,
        "parent_id": p_id,
        "source": source,
        "chunk_type": c_type,
        "breadcrumb": breadcrumb,
        "section_title": sec_title,
        "content": content,
        "parent_content": parent_content,
        "business_metadata": business_metadata,
        "prev_chunk_id": prev_id,
        "next_chunk_id": next_id,
        "table_data": table_data,
        "images": images_list,
    }

    if vector is not None:
        normalized["vector"] = vector

    return normalized


def normalize_searchable_chunks(raw_chunks):
    normalized = []
    for idx, raw_chunk in enumerate(raw_chunks):
        chunk = normalize_universal_chunk(raw_chunk)
        retrieval = chunk["business_metadata"].get("retrieval", {})
        if retrieval.get("role") == "attachment_only":
            continue
        if not chunk.get("chunk_id"):
            chunk["chunk_id"] = f"chunk_{idx}"
        normalized.append(chunk)
    link_chunk_sequence(normalized)
    return normalized


def run_auto_embedding(
    input_file=None,
    output_dir=None,
    force=False,
    batch_size=None,
    *,
    return_manifest=False
):
    """
    Tự động tạo vector nhúng từ input sang output kèm cơ chế chống trùng lặp.
    Bảo toàn 100% 13 trường của Target Universal Schema kèm trường 'vector' 1024-d.
    """
    cfg = Config()
    if batch_size is None:
        batch_size = getattr(cfg, "BATCH_SIZE", int(_EMB_CFG["batch_size"]))

    in_dir = PROJECT_ROOT / getattr(cfg, "EMBEDDING_INPUT_DIR", str(_EMB_CFG["input_dir"]))
    in_dir.mkdir(parents=True, exist_ok=True)

    if output_dir is not None:
        out_path = Path(output_dir)
    else:
        out_path = PROJECT_ROOT / getattr(cfg, "EMBEDDING_OUTPUT_DIR", str(_EMB_CFG["output_dir"]))
    out_path.mkdir(parents=True, exist_ok=True)

    state_file = out_path / str(_EMB_CFG["state_tracker_filename"])
    tracker = StateTracker(state_file)
    if force:
        tracker.clear()

    # 1. Locate input chunks file (prioritizing all_chunks.json with Universal Schema)
    target_in_file = None
    published_input = False
    manifest_name = str(_EMB_CFG["chunking_manifest_filename"])
    all_chunks_name = str(_EMB_CFG["all_chunks_filename"])
    input_chunks_name = str(_EMB_CFG["input_chunks_filename"])
    if input_file is not None:
        candidate_path = Path(input_file)
        if candidate_path.is_dir():
            manifest_in_dir = candidate_path / manifest_name
            all_in_dir = candidate_path / all_chunks_name
            if manifest_in_dir.exists():
                target_in_file = manifest_in_dir
                published_input = True
            elif all_in_dir.exists():
                target_in_file = all_in_dir
            else:
                target_in_file = candidate_path / input_chunks_name
        else:
            target_in_file = candidate_path
    else:
        chunking_out = PROJECT_ROOT / str(_EMB_CFG["chunking_output_dir"]) / all_chunks_name
        publication = chunking_out.parent / manifest_name
        if publication.exists():
            target_in_file = publication
            published_input = True
        elif chunking_out.exists():
            target_in_file = chunking_out
        else:
            default_in = in_dir / input_chunks_name
            if default_in.exists():
                target_in_file = default_in

    if target_in_file is None or not target_in_file.exists():
        if return_manifest:
            raise FileNotFoundError(f"Chunking publication not found: {target_in_file}")
        print(f"[Warning] Input chunks file not found: {target_in_file}")
        print(f"Please provide '{all_chunks_name}', '{manifest_name}', or '{input_chunks_name}' to the system.")
        return []

    print(f"\n{'='*75}")
    print(f"[MODULE 2: EMBEDDING] Input: {target_in_file.name} -> Output: {out_path}")
    print(f"{'='*75}")

    if target_in_file.name == manifest_name:
        published_input = True
    elif target_in_file.name == all_chunks_name and (target_in_file.parent / manifest_name).exists():
        published_input = True
    publication_manifest = None
    if published_input:
        from agent_banking.chunking.run_chunking import load_published_chunks
        if return_manifest:
            raw_chunks, publication_manifest = load_published_chunks(target_in_file.parent, return_manifest=True)
        else:
            raw_chunks = load_published_chunks(target_in_file.parent)
    else:
        if return_manifest:
            raise ValueError("A verified chunking publication is required")
        with open(target_in_file, "r", encoding="utf-8") as fp:
            raw_chunks = json.load(fp)

    if not isinstance(raw_chunks, list):
        raise ValueError("Embedding input must contain a list of chunks")
    require_index_ready(raw_chunks)

    # Sync file to in_dir if not present (auto mode only)
    in_copy = in_dir / input_chunks_name
    if input_file is None and output_dir is None and target_in_file != in_copy:
        try:
            with open(in_copy, "w", encoding="utf-8") as fp:
                json.dump(raw_chunks, fp, ensure_ascii=False, indent=2)
        except Exception:
            pass

    cache_filename = Path(str(_EMB_CFG["cache_db_path"])).name
    if hasattr(cfg, "STORAGE_DIR"):
        cache_db_path = str(Path(cfg.STORAGE_DIR) / cache_filename)
    else:
        cache_db_path = str(PROJECT_ROOT / str(_EMB_CFG["cache_db_path"]))

    emb_dim = getattr(cfg, "EMBEDDING_DIM", int(settings.env("EMBEDDING_DIM") or _EMB_CFG["embedding_dim"]))
    embedder = BankingEmbedder(
        dimension=emb_dim,
        model_name=getattr(cfg, "EMBEDDING_MODEL_1024", None),
        embedding_url=getattr(cfg, "EMBEDDING_URL", None),
        cache_db_path=cache_db_path,
    )

    # Normalize all raw_chunks to 13 Universal Schema fields and link sequence
    normalized_chunks = normalize_searchable_chunks(raw_chunks)

    # 2. Read existing output file if available for vector reuse
    existing_vectors = {}
    out_chunks_name = str(_EMB_CFG["output_chunks_filename"])
    prev_out_file = out_path / out_chunks_name
    if prev_out_file.exists():
        if not force:
            try:
                with open(prev_out_file, "r", encoding="utf-8") as fp:
                    prev_list = json.load(fp)
                    for item in prev_list:
                        cid = item.get("chunk_id")
                        v = item.get("vector")
                        if not v:
                            v = item.get("embedding")
                        if cid:
                            if v:
                                if len(v) == embedder.dimension:
                                    existing_vectors[cid] = v

            except Exception:
                existing_vectors = {}

    start_t = time.time()
    chunks_to_embed = []
    chunks_result_map = {}
    skipped_count = 0

    for idx, c in enumerate(normalized_chunks):
        cid = c.get("chunk_id")
        vp = embedder.format_virtual_passage(c)
        vp_hash = embedder._get_hash(vp)

        is_done = tracker.is_processed(cid, vp_hash)
        vec = None
        if is_done:
            if cid in existing_vectors:
                vec = existing_vectors[cid]

        if vec is None:
            cached_v = embedder._get_cached_vector(vp)
            if cached_v is not None:
                vec = cached_v

        if vec is not None:
            normalized_with_vec = normalize_universal_chunk(c, vec)
            chunks_result_map[cid] = normalized_with_vec
            tracker.record_processed(cid, vp_hash, {"dimension": len(vec), "source": "cache"})
            skipped_count += 1
        else:
            chunks_to_embed.append(c)

    print(f"[*] Total chunks: {len(normalized_chunks)} | Available in cache/output: {skipped_count} chunks")
    print(f"[*] Chunks requiring new embedding: {len(chunks_to_embed)} chunks")

    # 3. Embed new chunks
    new_embedded_count = 0
    if chunks_to_embed:
        t0 = time.time()
        newly_done = embedder.embed_chunks(chunks_to_embed, batch_size=batch_size)
        dt_embed = round(time.time() - t0, 2)
        new_embedded_count = len(newly_done)
        print(f"[*] Successfully embedded {new_embedded_count} new chunks in {dt_embed}s.")

        for c in newly_done:
            cid = c.get("chunk_id")
            vp = embedder.format_virtual_passage(c)
            vp_hash = embedder._get_hash(vp)
            vec = c.get("vector")
            if not vec:
                vec = c.get("embedding", [])
            tracker.record_processed(cid, vp_hash, {"dimension": len(vec), "source": "cloud_api"})
            chunks_result_map[cid] = normalize_universal_chunk(c, vec)

    # 4. Restore original chunk order
    final_embedded_chunks = []
    for c in normalized_chunks:
        cid = c.get("chunk_id")
        if cid in chunks_result_map:
            final_embedded_chunks.append(chunks_result_map[cid])
        else:
            raise ValueError("Missing embedding for current chunk: " + cid)

    tracker.save()
    total_elapsed = round(time.time() - start_t, 2)

    # 5. Export results
    out_file = out_path / out_chunks_name
    from agent_banking.chunking.run_chunking import atomic_json
    atomic_json(out_file, final_embedded_chunks)

    # Sample vectors for inspection
    sample_count = int(_EMB_CFG["sample_count"])
    preview_dims = int(_EMB_CFG["sample_vector_preview_dims"])
    sample_vectors = []
    for c in final_embedded_chunks[:sample_count]:
        vec = c.get("vector", [])
        v_head = []
        if vec:
            v_head = vec[:preview_dims]
        v_tail = []
        if vec:
            v_tail = vec[-preview_dims:]
        sample_vectors.append({
            "chunk_id": c.get("chunk_id"),
            "source": c.get("source"),
            "section_title": c.get("section_title"),
            "chunk_type": c.get("chunk_type"),
            "dimension": len(vec),
            "vector_head_5": v_head,
            "vector_tail_5": v_tail
        })

    sample_file = out_path / str(_EMB_CFG["sample_output_filename"])
    with open(sample_file, "w", encoding="utf-8") as fp:
        json.dump(sample_vectors, fp, ensure_ascii=False, indent=2)

    manifest_file = out_path / str(_EMB_CFG["output_manifest_filename"])
    manifest_data = {
        "module": "embedding",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": "configured",
        "dimension": embedder.dimension,
        "total_chunks": len(final_embedded_chunks),
        "skipped_chunks": skipped_count,
        "new_embedded_chunks": new_embedded_count,
        "total_elapsed_sec": total_elapsed
    }
    with open(manifest_file, "w", encoding="utf-8") as fp:
        json.dump(manifest_data, fp, ensure_ascii=False, indent=2)

    print(f"[Embedding Complete] {len(final_embedded_chunks)} vectors saved to: {out_file} (New: {new_embedded_count}, Skipped: {skipped_count}) in {total_elapsed}s")
    if return_manifest:
        return final_embedded_chunks, publication_manifest
    return final_embedded_chunks


def main():
    parser = argparse.ArgumentParser(description="Run Embedding Node (Input -> Output)")
    parser.add_argument("--force", action="store_true", help="Re-run everything from scratch")
    parser.add_argument("--batch-size", type=int, default=int(_EMB_CFG["batch_size"]), help="Batch size for embedding calls")
    parser.add_argument("--input", type=str, default=None, help="Input chunks file path")
    parser.add_argument("--output", type=str, default=None, help="Output directory path")
    args = parser.parse_args()
    run_auto_embedding(
        input_file=args.input,
        output_dir=args.output,
        force=args.force,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
