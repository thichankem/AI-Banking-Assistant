"""Banking Document Embedder with Type-Aware Virtual Passages and SQLite WAL cache."""

import math
import struct
import sqlite3
import hashlib

from agent_banking.config.settings import settings
from agent_banking.core.models import model_primary
from agent_banking.tracing.tracer import trace_span

_EMB_CFG = settings.section("embedding")


def _default_embedding_dim() -> int:
    """Return EMBEDDING_DIM from env if set, otherwise the configured default dimension."""
    raw = settings.env("EMBEDDING_DIM", "").strip()
    if raw:
        return int(raw)
    return int(_EMB_CFG["embedding_dim"])


def _embedding_defaults() -> tuple[str, int, str, str]:
    """Resolve primary embedding model defaults, falling back to env values on error."""
    try:
        primary = model_primary("embedding")
        return primary.model, primary.dimension, primary.api_key, primary.url
    except Exception:
        return (
            settings.env("EMBEDDING_MODEL"),
            _default_embedding_dim(),
            "",
            settings.env("EMBEDDING_URL"),
        )


class BankingEmbedder:
    """High-performance dense embedding pipeline for banking RAG."""

    def __init__(
        self,
        model_name=None,
        dimension=None,
        api_key=None,
        embedding_url=None,
        cache_db_path=None
    ):
        """Initialize embedding endpoint settings and create the SQLite WAL cache if enabled."""
        cfg_model, cfg_dim, cfg_key, cfg_url = _embedding_defaults()

        self.model_name = model_name
        if self.model_name is None:
            if cfg_model:
                self.model_name = cfg_model
            else:
                self.model_name = settings.env("EMBEDDING_MODEL")

        self.dimension = dimension
        if self.dimension is None:
            if cfg_dim:
                self.dimension = cfg_dim
            else:
                self.dimension = _default_embedding_dim()

        self.api_key = api_key
        if self.api_key is None:
            self.api_key = cfg_key

        self.embedding_url = embedding_url
        if self.embedding_url is None:
            if cfg_url:
                self.embedding_url = cfg_url
            else:
                self.embedding_url = settings.env("EMBEDDING_URL")

        self.cache_enabled = bool(_EMB_CFG["cache_enabled"])
        effective_cache_path = cache_db_path
        if not effective_cache_path:
            effective_cache_path = str(_EMB_CFG["cache_db_path"])

        self.cache_path = settings.path(effective_cache_path).resolve()

        self.last_cache_hits = 0
        self.last_cache_misses = 0
        if self.cache_enabled:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_cache()

    # -------------------------------------------------------------------------
    # 1. LOCAL SQLITE WAL CACHE LAYER
    # -------------------------------------------------------------------------
    def _connect_cache(self):
        """Open a SQLite connection to the embedding cache with configured timeouts."""
        conn = sqlite3.connect(self.cache_path, timeout=float(_EMB_CFG["sqlite_timeout_sec"]))
        conn.execute(f"PRAGMA busy_timeout={int(_EMB_CFG['sqlite_busy_timeout_ms'])};")
        return conn

    def _init_cache(self):
        """Initialize SQLite cache table with WAL PRAGMAs for high throughput."""
        conn = self._connect_cache()
        try:
            conn.execute(f"PRAGMA journal_mode={_EMB_CFG['sqlite_journal_mode']};")
            conn.execute(f"PRAGMA synchronous={_EMB_CFG['sqlite_synchronous']};")
            conn.execute(f"PRAGMA cache_size={int(_EMB_CFG['sqlite_cache_size_kb'])};")
            conn.execute(f"PRAGMA mmap_size={int(_EMB_CFG['sqlite_mmap_size_bytes'])};")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    hash_key TEXT PRIMARY KEY,
                    vector BLOB NOT NULL
                );
            """)
            conn.commit()
        finally:
            conn.close()

    def _get_hash(self, virtual_passage):
        """Compute deterministic SHA-256 hash over formatted virtual passage."""
        if virtual_passage is not None:
            clean_text = str(virtual_passage).strip()
        else:
            clean_text = ""
        key_version = str(_EMB_CFG["cache_key_version"])
        key_material = f"{key_version}:{self.embedding_url}:{self.model_name}:{self.dimension}:{self._passage_limit()}:{clean_text}"
        return hashlib.sha256(key_material.encode("utf-8")).hexdigest()

    def _decode_cached_vector(self, blob):
        """Unpack a cached float32 BLOB and reject non-finite or near-zero vectors."""
        try:
            vector = list(struct.unpack(f"{self.dimension}f", blob))
        except (struct.error, TypeError):
            return None
        squared_norm = sum(value * value for value in vector)
        if not math.isfinite(squared_norm) or squared_norm <= float(_EMB_CFG["l2_norm_epsilon"]):
            return None
        return vector

    def _get_cached_vector(self, virtual_passage):
        """
        Retrieve cached vector for a virtual passage string.
        Supports backward compatibility across prefixed and unprefixed representations.
        """
        if not self.cache_enabled:
            return None
        if virtual_passage is None:
            return None

        clean_str = str(virtual_passage).strip()
        if not clean_str:
            return None

        passage_prefix = str(_EMB_CFG["passage_prefix"])
        prefix_len = len(passage_prefix)
        if clean_str.startswith(passage_prefix):
            alternative = clean_str[prefix_len:].strip()
        else:
            alternative = f"{passage_prefix} {clean_str}"
        hashes = (self._get_hash(clean_str), self._get_hash(alternative))
        conn = self._connect_cache()
        try:
            for key in hashes:
                row = conn.execute("SELECT vector FROM cache WHERE hash_key = ?", (key,)).fetchone()
                if row and (vector := self._decode_cached_vector(row[0])) is not None:
                    return vector
        finally:
            conn.close()
        return None

    def _get_cached_vectors_batch(self, hashes):
        """Query batch of vectors from SQLite WAL by hash keys."""
        if not self.cache_enabled or not hashes:
            return {}
        results = {}
        unique_hashes = list(set(hashes))
        batch_size = int(_EMB_CFG["cache_query_batch_size"])

        conn = self._connect_cache()
        try:
            for i in range(0, len(unique_hashes), batch_size):
                sub_hashes = unique_hashes[i:i + batch_size]
                placeholders = ",".join("?" for _ in sub_hashes)
                cursor = conn.execute(
                    f"SELECT hash_key, vector FROM cache WHERE hash_key IN ({placeholders})",
                    sub_hashes
                )
                for h, blob in cursor.fetchall():
                    vector = self._decode_cached_vector(blob)
                    if vector is not None:
                        results[h] = vector
        finally:
            conn.close()
        return results

    def _save_cache_batch(self, items):
        """Persist batch of binary BLOB vectors into SQLite WAL."""
        if not self.cache_enabled or not items:
            return
        records = []
        for h, vec in items:
            blob = struct.pack(f"{self.dimension}f", *vec)
            records.append((h, blob))

        conn = self._connect_cache()
        try:
            conn.executemany("INSERT OR REPLACE INTO cache (hash_key, vector) VALUES (?, ?);", records)
            conn.commit()
        finally:
            conn.close()

    # -------------------------------------------------------------------------
    # 2. VIRTUAL PASSAGE FORMATTING (Type-Aware & Lossless)
    # -------------------------------------------------------------------------
    @staticmethod
    def _extract_image_descriptions(images):
        """Extract captions and descriptions from image metadata list."""
        if not images or not isinstance(images, list):
            return ""
        descriptions = []
        for img in images:
            if isinstance(img, dict):
                raw_cap = None
                for key in _EMB_CFG["image_caption_fields"]:
                    candidate = img.get(key)
                    if candidate is not None and str(candidate).strip():
                        raw_cap = candidate
                        break
                if raw_cap is not None:
                    cap = str(raw_cap).strip()
                    if cap and cap not in descriptions:
                        descriptions.append(cap)
        if descriptions:
            return " | ".join(descriptions)
        return ""

    def format_virtual_passage(self, chunk):
        """
        Format Type-Aware Virtual Passage for dense retrieval.
        Categorizes by 3 chunk types: 'text', 'table', 'multimodal'.
        Preserves 100% of raw content in chunk['content'].
        Prevents double prefixing of context tags and passage: prefix.
        """
        if not isinstance(chunk, dict):
            return ""

        metadata = chunk.get("business_metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        if metadata.get("schema_version") == "2.0":
            from agent_banking.chunking.universal.enrichment.contextual_enricher import strip_ui_noise_for_context
            from agent_banking.chunking.universal.text.token_budget import format_passage_fields
            retrieval = dict(metadata.get("retrieval", {}))
            content = chunk.get("content", "")
            source_name = str(chunk.get("source", ""))
            table = chunk.get("table_data")
            if isinstance(table, dict) and "excel" not in table and retrieval.get("embedding_content"):
                # The chunk planner retains a bounded preview for consumers
                # that accept one passage. Ingestion windows the full table view.
                retrieval.pop("passage_content", None)
            if not table and "HDSD " in source_name:
                if "passage_content" in retrieval:
                    cleaned_passage = strip_ui_noise_for_context(str(retrieval.get("passage_content", "")))
                    if cleaned_passage:
                        retrieval["passage_content"] = cleaned_passage
                elif "embedding_content" in retrieval:
                    cleaned_embed = strip_ui_noise_for_context(str(retrieval.get("embedding_content", "")))
                    if cleaned_embed:
                        retrieval["embedding_content"] = cleaned_embed
                else:
                    cleaned_content = strip_ui_noise_for_context(str(content))
                    if cleaned_content:
                        content = cleaned_content
            return format_passage_fields(content, retrieval)

        # Retrieve raw content from content or original_text
        raw_content = chunk.get("content")
        if raw_content is None:
            raw_content = chunk.get("original_text")
        if raw_content is None:
            raw_content = ""
        raw_content = str(raw_content).strip()

        passage_prefix = str(_EMB_CFG["passage_prefix"])
        prefix_len = len(passage_prefix)
        legacy_markers = tuple(_EMB_CFG["legacy_prefix_markers"])
        labels = dict(_EMB_CFG["labels"])

        # Clean duplicate prefix markers
        clean_content = raw_content
        changed = True
        while changed:
            changed = False
            if clean_content.startswith(passage_prefix):
                clean_content = clean_content[prefix_len:].strip()
                changed = True
            else:
                has_prefix = False
                for marker in legacy_markers:
                    if clean_content.startswith(marker):
                        has_prefix = True
                        break

                if has_prefix:
                    end_idx = clean_content.find("]")
                    if end_idx != -1:
                        clean_content = clean_content[end_idx + 1:].strip()
                        changed = True

        # Extract breadcrumb and section title
        breadcrumb = chunk.get("breadcrumb")
        if breadcrumb is None:
            breadcrumb = ""
        breadcrumb = str(breadcrumb).strip()

        section_title = chunk.get("section_title")
        if section_title is None:
            section_title = ""
        section_title = str(section_title).strip()

        # Resolve chunk type
        chunk_type = chunk.get("chunk_type")
        if chunk_type is None:
            chunk_type = "text"
        chunk_type = str(chunk_type).lower().strip()

        table_data = chunk.get("table_data")
        images = chunk.get("images")
        if images is None:
            images = []

        # Branch logic by chunk type
        if chunk_type == "table" or table_data:
            # Table branch
            header_parts = []
            table_lbl = labels["table_header"]
            if section_title:
                header_parts.append(f"{table_lbl}: {section_title}")
            else:
                header_parts.append(table_lbl)

            if breadcrumb:
                header_parts.append(f"{labels['context_header']}: {breadcrumb}")

            tag_header = " | ".join(header_parts)
            prefix = f"{passage_prefix} [{tag_header}]\n"

            # Enrich column headers if available
            col_context = ""
            cols_lbl = labels["columns_tag"]
            if isinstance(table_data, dict):
                cols = table_data.get("headers")
                if not cols:
                    cols = table_data.get("columns")
                if cols and isinstance(cols, list):
                    clean_cols = [str(c).strip() for c in cols if c is not None and str(c).strip()]
                    if clean_cols:
                        col_context = f"[{cols_lbl}: {', '.join(clean_cols)}]\n"
            elif isinstance(table_data, list) and len(table_data) > 0 and isinstance(table_data[0], list):
                clean_cols = [str(c).strip() for c in table_data[0] if c is not None and str(c).strip()]
                if clean_cols:
                    col_context = f"[{cols_lbl}: {', '.join(clean_cols)}]\n"

            body = f"{col_context}{clean_content}"

            img_desc = self._extract_image_descriptions(images)
            if img_desc:
                body = f"{body}\n[{labels['illustration_tag']}: {img_desc}]"

            return f"{prefix}{body}".strip()

        elif chunk_type in ("multimodal", "image", "chart") or (images and len(images) > 0 and not clean_content):
            # Multimodal branch
            header_parts = []
            mm_lbl = labels["multimodal_header"]
            if section_title:
                header_parts.append(f"{mm_lbl}: {section_title}")
            else:
                header_parts.append(mm_lbl)

            if breadcrumb:
                header_parts.append(f"{labels['context_header']}: {breadcrumb}")

            tag_header = " | ".join(header_parts)
            prefix = f"{passage_prefix} [{tag_header}]\n"

            img_desc = self._extract_image_descriptions(images)
            body_parts = []
            if clean_content:
                body_parts.append(clean_content)
            if img_desc and img_desc not in clean_content:
                body_parts.append(f"[{labels['image_description_tag']}: {img_desc}]")

            body = "\n".join(body_parts)
            return f"{prefix}{body}".strip()

        else:
            # Text branch
            header_parts = []
            if breadcrumb:
                header_parts.append(f"{labels['context_header']}: {breadcrumb}")
            if section_title:
                header_parts.append(f"{labels['section_header']}: {section_title}")

            if header_parts:
                tag_header = " | ".join(header_parts)
                prefix = f"{passage_prefix} [{tag_header}]\n"
            else:
                prefix = f"{passage_prefix} "

            parent_content = chunk.get("parent_content")
            if parent_content is None:
                parent_content = ""
            parent_content = str(parent_content).strip()

            clean_parent = parent_content
            if clean_parent.startswith(passage_prefix):
                clean_parent = clean_parent[prefix_len:].strip()

            max_parent_chars = int(_EMB_CFG["max_parent_summary_chars"])
            if clean_parent and len(clean_parent) <= max_parent_chars and clean_parent != clean_content:
                body = f"{clean_content}\n[{labels['parent_summary_tag']}: {clean_parent}]"
            else:
                body = clean_content

            img_desc = self._extract_image_descriptions(images)
            if img_desc:
                body = f"{body}\n[{labels['attached_images_tag']}: {img_desc}]"

            return f"{prefix}{body}".strip()

    # -------------------------------------------------------------------------
    # 3. L2 NORMALIZATION
    # -------------------------------------------------------------------------
    @staticmethod
    def _l2_normalize(vec):
        """Return the L2-normalized vector when normalization is enabled and norm exceeds epsilon."""
        if not bool(_EMB_CFG["normalize_embeddings"]):
            return list(vec)
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > float(_EMB_CFG["l2_norm_epsilon"]):
            return [x / norm for x in vec]
        return vec

    # -------------------------------------------------------------------------
    # 4. API CALL & LOCAL FALLBACK
    # -------------------------------------------------------------------------
    def _call_api(self, texts, input_type="passage"):
        """Validate passages and call the configured cloud embedding endpoint."""
        if not texts:
            return []
        self._validate_passages(texts)

        # 1. Attempt cloud endpoint if configured
        if not (self.embedding_url and self.api_key and self.model_name):
            raise RuntimeError("Cloud embedding model, endpoint and credential are required")
        from agent_banking.chunking.universal.models.text_client import cloud_json

        eps = float(_EMB_CFG["l2_norm_epsilon"])

        def validate(body):
            """Verify response item indices, dimensions, finiteness, and normalize returned vectors."""
            if not isinstance(body, dict):
                raise ValueError("Invalid embedding response")
            items = body.get("data")
            if (not isinstance(items, list) or len(items) != len(texts)
                    or not all(isinstance(item, dict) and type(item.get("index")) is int for item in items)):
                raise ValueError("Incomplete or misindexed embedding response")
            items = sorted(items, key=lambda item: item["index"])
            results = []
            for index, item in enumerate(items):
                if item["index"] != index:
                    raise ValueError("Incomplete or misindexed embedding response")
                vector = item.get("embedding")
                if (not isinstance(vector, list) or len(vector) != self.dimension
                        or not all(type(value) in (int, float) for value in vector)):
                    raise ValueError("Embedding response has invalid dimension or nonfinite values")
                try:
                    squared_norm = sum(float(value) ** 2 for value in vector)
                except OverflowError:
                    raise ValueError("Embedding API returned an invalid vector norm") from None
                if not math.isfinite(squared_norm) or squared_norm <= eps:
                    raise ValueError("Embedding API returned an invalid or zero vector norm")
                results.append(self._l2_normalize(vector))
            return results

        payload = {
            "model": self.model_name,
            "input": texts,
            "dimensions": self.dimension,
            "encoding_format": str(_EMB_CFG["encoding_format"]),
            "input_text_truncate": str(_EMB_CFG["input_text_truncate"]),
            "input_type": input_type,
        }
        body = cloud_json(self.embedding_url, self.api_key, payload,
                          model_module="embedding", validate=validate, dimension=self.dimension)
        return validate(body)

    def _passage_limit(self):
        """Resolve and range-check MAX_PASSAGE_TOKENS against configured limits."""
        raw_limit = settings.env("MAX_PASSAGE_TOKENS", "")
        if raw_limit.strip() != "":
            limit = int(raw_limit.strip())
        else:
            limit = int(_EMB_CFG["max_passage_tokens"])
        min_limit = int(_EMB_CFG["min_passage_tokens_limit"])
        max_limit = int(_EMB_CFG["max_passage_tokens_limit"])
        if not min_limit <= limit <= max_limit:
            raise ValueError(f"MAX_PASSAGE_TOKENS must be between {min_limit} and {max_limit}")
        return limit

    def _validate_passages(self, texts):
        """Reject passages exceeding the token limit when the tokenizer is available."""
        max_tokens = self._passage_limit()
        try:
            from agent_banking.chunking.universal.text.token_budget import get_tokenizer
            tokenizer = get_tokenizer()
        except (ImportError, OSError, RuntimeError):
            return
        counts = [len(tokenizer.encode(str(text)).ids) for text in texts]
        if any(count > max_tokens for count in counts):
            raise ValueError("Passage exceeds " + str(max_tokens) + " tokens; rechunk before embedding (max=" + str(max(counts)) + ")")

    def _passage_windows(self, passage):
        """Split an oversized passage into token-bounded windows weighted by token count."""
        from agent_banking.chunking.universal.text.boundaries import safe_boundaries
        from agent_banking.chunking.universal.text.token_budget import TokenBudget, get_tokenizer

        limit = self._passage_limit()
        budget = TokenBudget(limit, limit, get_tokenizer())
        if budget.count(passage) <= limit:
            return [(passage, 1)]
        passage_prefix = str(_EMB_CFG["passage_prefix"])
        prefix = passage_prefix + "\n"
        text = passage.removeprefix(passage_prefix).lstrip("\n")
        # Embedding windows can split math notation while the original chunk keeps it intact.
        spans = budget.split(text, lambda fragment: budget.count(prefix + fragment) <= limit,
                             align_words=True, boundaries=safe_boundaries(text, protect_markup=False))
        return [(prefix + fragment, budget.count(fragment)) for _, _, fragment in spans if fragment.strip()]

    # -------------------------------------------------------------------------
    # 5. PUBLIC APPLICATION INTERFACE
    # -------------------------------------------------------------------------
    def embed_text(self, text, is_query=False):
        """Generate embedding vector for a single text or query."""
        if text is None:
            text = ""

        if is_query:
            input_type = "query"
            query_prefix = str(_EMB_CFG["query_prefix"])
            if text.startswith(query_prefix):
                virtual_passage = text
            else:
                virtual_passage = f"{query_prefix}{text}"
        else:
            input_type = "passage"
            chunk_mock = {"content": text, "chunk_type": "text"}
            virtual_passage = self.format_virtual_passage(chunk_mock)

        if not is_query:
            self._validate_passages([virtual_passage])
        else:
            from agent_banking.chunking.universal.text.boundaries import safe_boundaries
            from agent_banking.chunking.universal.text.token_budget import TokenBudget, get_tokenizer

            limit = self._passage_limit()
            budget = TokenBudget(limit, limit, get_tokenizer())
            if budget.count(virtual_passage) > limit:
                cached_long = self._get_cached_vector(virtual_passage)
                if cached_long:
                    return cached_long
                query_prefix = str(_EMB_CFG["query_prefix"])
                body = virtual_passage.removeprefix(query_prefix).lstrip("\n")
                spans = budget.split(
                    body,
                    lambda fragment: budget.count(query_prefix + fragment) <= limit,
                    align_words=True,
                    boundaries=safe_boundaries(body, protect_markup=False),
                )
                windows = [
                    (query_prefix + fragment, max(1, budget.count(fragment)))
                    for _, _, fragment in spans
                    if fragment.strip()
                ]
                if not windows:
                    windows = [(query_prefix + body[:max(1, limit)], 1)]
                win_vectors = self._call_api([w_text for w_text, _ in windows], input_type="query")
                if not win_vectors or len(win_vectors) != len(windows):
                    return [0.0] * self.dimension
                pooled = [0.0] * self.dimension
                for (_, weight), w_vec in zip(windows, win_vectors):
                    for dim_i, val in enumerate(w_vec):
                        pooled[dim_i] += val * weight
                norm_vec = self._l2_normalize(pooled)
                if any(norm_vec):
                    self._save_cache_batch([(self._get_hash(virtual_passage), norm_vec)])
                return norm_vec
        if is_query:
            with trace_span(
                "query_embedding",
                run_type="embedding",
                model=self.model_name,
                dimension=self.dimension,
            ) as span_details:
                cached = self._get_cached_vector(virtual_passage)
                if cached:
                    span_details["cache_hit"] = True
                    span_details["result"] = "cache_hit"
                    return cached
                span_details["cache_hit"] = False
                vectors = self._call_api([virtual_passage], input_type=input_type)
                if vectors:
                    h = self._get_hash(virtual_passage)
                    self._save_cache_batch([(h, vectors[0])])
                    span_details["result"] = "api_ok"
                    return vectors[0]
                span_details["result"] = "fallback_zero"
                return [0.0] * self.dimension

        cached = self._get_cached_vector(virtual_passage)
        if cached:
            return cached

        vectors = self._call_api([virtual_passage], input_type=input_type)
        if vectors:
            h = self._get_hash(virtual_passage)
            self._save_cache_batch([(h, vectors[0])])
            return vectors[0]
        return [0.0] * self.dimension

    def embed_query(self, query):
        """Generate embedding vector for a search query."""
        return self.embed_text(query, is_query=True)

    def embed_chunks(self, chunks, batch_size=int(_EMB_CFG["batch_size"])):
        """
        Embed a list of chunks, attaching dense vector to each chunk.
        Preserves 100% of chunk content in chunk['content'].
        """
        if not chunks:
            return []
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        from agent_banking.chunking.universal.planning.schema import require_index_ready

        require_index_ready(chunks)

        self.last_cache_hits = 0
        self.last_cache_misses = 0

        # Step 1: Format virtual passage and compute hash
        passages = []
        hashes = []
        for c in chunks:
            vp = self.format_virtual_passage(c)
            passages.append(vp)
            hashes.append(self._get_hash(vp))

        # Step 2: Query batch from SQLite cache
        cached_map = self._get_cached_vectors_batch(hashes)

        to_fetch_indices = []
        to_fetch_passages = []
        to_fetch_hashes = []

        for idx, (c, vp, h) in enumerate(zip(chunks, passages, hashes)):
            if h in cached_map:
                c["vector"] = cached_map[h]
                self.last_cache_hits += 1
            else:
                to_fetch_indices.append(idx)
                to_fetch_passages.append(vp)
                to_fetch_hashes.append(h)
                self.last_cache_misses += 1

        # Step 3: Call API for chunks not present in cache
        if to_fetch_passages:
            from itertools import groupby

            indexed = zip(to_fetch_indices, to_fetch_passages, to_fetch_hashes)
            for _, group in groupby(indexed, key=lambda item: chunks[item[0]].get("source")):
                entries = list(group)
                windows = [(index, text, weight) for index, passage, _ in entries
                           for text, weight in self._passage_windows(passage)]
                combined = {index: [0.0] * self.dimension for index, _, _ in entries}
                for i in range(0, len(windows), batch_size):
                    batch = windows[i:i + batch_size]
                    vectors = self._call_api([text for _, text, _ in batch], input_type="passage")
                    if len(vectors) != len(batch):
                        raise ValueError("Embedding response omitted one or more passage windows")
                    for (index, _, weight), vector in zip(batch, vectors):
                        for dimension, value in enumerate(vector):
                            combined[index][dimension] += value * weight
                cache_to_save = []
                for index, _, digest in entries:
                    vector = self._l2_normalize(combined[index])
                    if not any(vector):
                        raise ValueError("Cannot embed a passage without searchable text")
                    chunks[index]["vector"] = vector
                    cache_to_save.append((digest, vector))
                self._save_cache_batch(cache_to_save)

        return chunks

    def embed_documents(self, texts, batch_size=int(_EMB_CFG["batch_size"])):
        """Generate vectors for a list of raw text documents."""
        if not texts:
            return []
        chunks = [{"content": t, "chunk_type": "text"} for t in texts]
        self.embed_chunks(chunks, batch_size=batch_size)
        results = []
        for c in chunks:
            v = c.get("vector")
            if v:
                results.append(v)
            else:
                results.append([0.0] * self.dimension)
        return results


# Backward compatibility aliases
