# mas_survey/run.py
"""
Core retrieval, fusion, and prediction utilities for the MAS pipeline.

Includes:
- Sparse retrieval (Whoosh BM25F)
- Optional dense search (FAISS / NumPy) with PRF centroid
- RRF fusion and simple reranking (Together API)
- Heuristic keyword-vote distributions
- Helper functions for text and snippets

Typical use:
------------
1. Build indexes:
   python -m index.build --config config.yaml

2. Generate probe sets (ranker + classifier):
   python -m probes.make_probes --config config.yaml

3. Run intrinsic evaluations:
   python -m intrinsic_eval --config config.yaml

Environment:
------------
- TOGETHER_API_KEY: required if `retrieve.rerank.enabled = true` or `predict.method = together_zero_shot`


Data format:
------------
- Each entry in `documents.jsonl` must have a unique "id" and at least one 
  non-empty field: "title", "description", "post_content", or "content".

- The `id_to_embedding.npz` file must contain aligned "ids" and "embeddings" arrays 
  (shapes `(N,)` and `(N, D)`), or a dict format:
      {"id_to_embedding": {id: vector}}
  for compatibility with custom builds.
"""


import os, json, csv, yaml, argparse, time, math, requests, html
import numpy as np
import re
from whoosh import index, scoring
from whoosh.qparser import MultifieldParser, OrGroup
from whoosh.query import Every, Or, Term
try:
    import faiss
except Exception:
    faiss = None
try:
    from transformers import pipeline
except Exception:
    pipeline = None


# --- Utils --------------------------------------------------------------------
def _retry_post(url, headers, payload, timeout=45, retries=3, backoff=1.8, ok_503_coldstart=True):
    """Send a POST request with retries and exponential backoff.

    If enabled, 503 errors are treated as temporary cold-starts and retried.

    Inputs:
      url (str): The endpoint URL.
      headers (dict): Request headers (e.g., Authorization, Content-Type).
      payload (dict): JSON data to send in the body.
      timeout (int): Timeout in seconds for each request.
      retries (int): Maximum number of retry attempts.
      backoff (float): Factor to increase delay after each failure.
      ok_503_coldstart (bool): Retry on 503 if True.

    Returns:
     dict | list: Parsed JSON response.

    Raises:
      Exception: After all retries fail.
    """
    delay = 2.0
    last = None
    for i in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if ok_503_coldstart and r.status_code == 503:
                time.sleep(delay); delay *= backoff; continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(delay); delay *= backoff
    raise last

def _safe_json(text):
    
    """Tries to parse a JSON string.

    If it fails, it clips from the first '{' to the last '}' and tries again.

    Args: text (str): The input text.

    Returns: dict | list | None: Parsed data or None if both attempts fail.
    """

    try:
        return json.loads(text)
    except Exception:
        # try to cut to first/last braces
        s = text.find("{"); e = text.rfind("}")
        if s != -1 and e != -1 and e > s:
            try: return json.loads(text[s:e+1])
            except Exception: pass
        return None
    
# --- Supports builder ---------------------------------------------------------
def load_corpus_ids(documents_path: str) -> set:
    """
    Read documents.jsonl and return a set of valid doc IDs (strings).
    Input: documents_path : str

    Returns: set[str]. Unique IDs present in the corpus. Malformed lines are skipped.
    """
    ids = set()
    with open(documents_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                did = str(obj.get("id", "")).strip()
                if did:
                    ids.add(did)
            except Exception:
                # skip malformed lines gracefully
                pass
    return ids


def build_supports(
    primary_ids,                 
    target_k=100,
    pad_sources=None,            # lists to draw from if primary is short
    corpus_ids=None              # set of valid IDs from documents.jsonl
    ):
    """Create exactly `target_k` unique IDs in order, filtered by corpus if given.
    Steps:
    1) Start with `primary_ids`
    2) If not enough, add from `pad_sources`
    3) If still short, fill from sorted `corpus_ids`
    Inputs:
      primary_ids (list[str]): Main ordered list of IDs.
      target_k (int): Number of IDs to return.
      pad_sources (list[list[str]] | None): Extra lists to fill gaps.
      corpus_ids (set[str] | None): Keep only IDs found in this set.
    Returns: list[str]: Exactly `target_k` unique IDs.
    """
    corpus_ids = corpus_ids or set()
    pad_sources = pad_sources or []

    out, seen = [], set()

    def push_from(seq):
        for x in seq:
            did = str(x).strip()
            if not did:
                continue
            if corpus_ids and did not in corpus_ids:
                continue
            if did in seen:
                continue
            out.append(did)
            seen.add(did)
            if len(out) >= target_k:
                return True
        return False

    # 1) take from the primary list first
    if push_from(primary_ids):
        return out

    # 2) deterministically pad from extra sources
    for src in (pad_sources or []):
        if push_from(src):
            return out

    # 3) still short? last resort: pad from the entire corpus (stable order)
    if corpus_ids and len(out) < target_k:
        for did in sorted(corpus_ids):
            if did in seen:
                continue
            out.append(did)
            seen.add(did)
            if len(out) >= target_k:
                break

    return out[:target_k]



# --- Data IO ------------------------------------------------------------------

def load_questions(path):
    """Load questions from a JSON file and flatten them into a simple list.

    Input JSON format:
    {"<question text>": {
    "distribution": {"OptA": 0, "OptB": 0, ...},
    "supports": []
      },
    ...
    }
    Input: path (str): Path to the JSON file.
    Returns: list[dict]: [{"question": str, "options": [str, ...]}, ...]
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object at top level in {path}, got {type(raw)}")

    out = []
    for qtext, obj in raw.items():
        dist = (obj or {}).get("distribution") or {}
        opts = list(dist.keys())
        if not opts:
            raise ValueError(f"No options found under 'distribution' for question: {qtext[:80]}")
        out.append({"question": str(qtext), "options": opts})
    return out



def _iter_jsonl(path):
    """Read a .jsonl file and yield one JSON object per line.

    Inputs:
        path (str): Path to the .jsonl file.

    Outputs:
        dict: Parsed object from each non-empty line.
    """
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            yield json.loads(line)

def get_doc_text_by_id(documents_path, doc_id):
    """Get a representative text field for a document by ID.

    Inputs: documents_path (str): Path to the documents file; doc_id (str): Document ID to look up.

    Returns: str: Clean text if found, otherwise an empty string.
    """
    for obj in _iter_jsonl(documents_path):
        if str(obj.get("id")) == str(doc_id):
            for k in ("text","content","post_content","body","description","title"):
                if k in obj and obj[k]:
                    return str(obj[k])
            return ""
    return ""


_TAG_RE = re.compile(r"<[^>]+>")

def _clean_text(x: str) -> str:
    """Decode HTML entities, strip tags, collapse whitespace."""
    if not x:
        return ""
    # HTML decode then strip tags
    s = html.unescape(x)
    s = _TAG_RE.sub(" ", s)
    # collapse whitespace
    return re.sub(r"\s+", " ", s).strip()

def _fetch_snippets_batch(documents_path, ids, max_chars=700):
    """Get short, cleaned snippets for a list of document IDs.

    Inputs:
    documents_path (str): Path to the documents file.
    ids (list[str]): Document IDs to fetch.
    max_chars (int): Max length for each snippet.

    Returns: dict[str, str]: {doc_id: snippet}, keeping the same order (missing → "").
    """
    
    wanted = set(map(str, ids))
    found = {}
    for obj in _iter_jsonl(documents_path):
        oid = str(obj.get("id"))
        if oid in wanted:
            # tolerate multiple text fields
            for k in ("text","content","post_content","body","description","title"):
                if k in obj and obj[k]:
                    txt = _clean_text(str(obj[k]))
                    found[oid] = txt[:max_chars]
                    break
            if len(found) == len(wanted):
                break
    # preserve original order; fill blanks with ""
    return {str(d): found.get(str(d), "") for d in ids}



# --- Text normalize / query expand -------------------------------------------
_WS = re.compile(r"\s+")

def normalize_query(q: str, ascii_only: bool = False) -> str:
    """Trim and normalise whitespace; optionally strip to ASCII."""
    q = (q or "").strip()
    if ascii_only:
        # Enable only when ASCII-limiting is required; otherwise keep Unicode.
        q = re.sub(r"[^\x00-\x7F]+", " ", q)
    q = _WS.sub(" ", q)
    return q

def maybe_expand_query(qnorm: str, options, cfg) -> str:
    """Optionally add option strings to the query if enabled in config.

    Controlled by: retrieve.query.expand_with_options : bool

    Inputs: 
      qnorm (str): Normalised question text.
      options (list[str] | None): Option strings from the question.
      cfg (dict): Loaded YAML config.

    Returns: str: Query text, possibly with options added.
    """
    qcfg = (cfg.get("retrieve", {}) or {}).get("query", {}) or {}
    expand = bool(qcfg.get("expand_with_options", False))
    only_for = set(map(str, (qcfg.get("expand_only_for_methods", []) or [])))
    method = str(((cfg.get("predict", {}) or {}).get("method")) or "")
    if only_for and method not in only_for:
        expand = False
    if expand and options:
        qnorm = qnorm + " " + " ".join(map(str, options))
    return qnorm


# --- Sparse retrieval (Whoosh BM25) ------------------------------------------
cfg_bm25_k1 = 1.2
cfg_bm25_b  = 0.75
cfg_field_B = {}  

def _open_searcher(ix):
    # BM25F supports per-field B through field_B. There is no runtime “field_weights”.
    return ix.searcher(weighting=scoring.BM25F(K1=cfg_bm25_k1, B=cfg_bm25_b, field_B=cfg_field_B))

def retrieve_ids(ix, qtext, topk, k1, b, keep_top_pct=100, precise_min=120):
    """Run BM25F retrieval across multiple fields (Whoosh).

    Returns up to `topk` results, keeping at least: max(keep_top_pct% of hits, precise_min) 
    to allow room for fusion or reranking.
    
    Inputs:
      ix (whoosh.index.FileIndex): The Whoosh index.
      qtext (str): Query text.
      topk (int): Max number of hits to return.
      k1 (float): BM25 term saturation parameter.
      b (float): BM25 length normalization parameter.
      keep_top_pct (int): Minimum percentage of hits to keep.
      precise_min (int): Minimum number of hits to keep.

    Returns: list[str]: Ranked document IDs.
    """
    global cfg_bm25_k1, cfg_bm25_b
    cfg_bm25_k1, cfg_bm25_b = float(k1), float(b)

    fields = ["title", "description", "post_content", "content"]
    parser = MultifieldParser(fields, schema=ix.schema, group=OrGroup)

    q = parser.parse(qtext) if qtext else Every()
    with _open_searcher(ix) as s:
        hits = s.search(q, limit=topk)
        ids = [str(h["id"]) if "id" in h else str(h.get("doc_id", "")) for h in hits]

    # keep-top gate (be generous so supports can reach 100)
    n_keep = max(int(len(ids) * (keep_top_pct / 100.0)), int(precise_min))
    return ids[:min(int(topk), n_keep)]



# --- Dense retrieval (FAISS/NumPy) -------------------------------------------
def _to_str(x):
    return x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)

def _load_embeddings_npz(emb_path):
    """Load embeddings from an NPZ file in array or dict format.

    Accepted formats:
       - {'ids': (N,), 'embeddings': (N, D)}
       - {'id_to_embedding': {id: vector}}
    
    Returns: tuple[np.ndarray, np.ndarray]: (ids, embeddings)
    """
    arr = np.load(emb_path, allow_pickle=True)
    ids_list, vecs_list = [], []
    if "id_to_embedding" in arr:
        id2e = arr["id_to_embedding"].item()
        for k, v in id2e.items():
            ids_list.append(_to_str(k))
            vecs_list.append(np.asarray(v, dtype=np.float32))
    elif "ids" in arr and "embeddings" in arr:
        ids_raw = arr["ids"]
        embs    = arr["embeddings"]
        for k, v in zip(ids_raw, embs):
            ids_list.append(_to_str(k))
            vecs_list.append(np.asarray(v, dtype=np.float32))
    else:
        raise ValueError(
            f"Embeddings NPZ must contain 'id_to_embedding' or ('ids','embeddings'). "
            f"Found keys: {list(arr.keys())}"
        )
    ids = np.array(ids_list, dtype=object)
    vecs = np.vstack(vecs_list).astype(np.float32)
    return ids, vecs

def load_dense_artifacts(cfg):
    """Prepare dense-search artifacts (optional).

    Returns:
    
    dict | None
        {
          'ids': np.ndarray(object),
          'vecs': np.ndarray(float32),       # normalised if configured
          'faiss': faiss.IndexFlatIP | None,
          'normalize': bool,
          'emb_map': dict[str, np.ndarray]   # for PRF
        } or None if disabled/missing.
    """
    dcfg = (cfg.get("index", {}) or {}).get("dense", {}) or {}
    if not dcfg.get("enabled", False):
        return None

    # pick embeddings path for current mode ("mini", "full" or "final_submission")
    mode = cfg.get("mode", "mini")
    if mode in ("full", "final_submission"):
        emb_path = (cfg.get("data", {}).get(mode, {}) or {}).get("embeddings_npz")
    else:
        emb_path = (cfg.get("data", {}).get("mini", {}) or {}).get("embeddings_npz")

    if not emb_path or not os.path.exists(emb_path):
        print(f"[Dense] embeddings_npz not found for mode={mode}: {emb_path}. Dense disabled.")
        return None

    ids, vecs = _load_embeddings_npz(emb_path)

    # normalize row vectors if configured (cosine via IP)
    do_norm = bool(dcfg.get("normalize", True))
    if do_norm:
        n = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        vecs = vecs / n

    # id -> embedding map for PRF
    emb_map = {ids[i]: vecs[i] for i in range(len(ids))}

    # optional FAISS index
    faiss_index = None
    if dcfg.get("engine", "faiss") == "faiss":
        try:
            import faiss  # optional
            faiss_index = faiss.IndexFlatIP(vecs.shape[1])  # cosine if vectors are L2-normalised
            faiss_index.add(vecs)
        except Exception as e:
            print(f"[Dense] FAISS unavailable ({e}); falling back to NumPy.")

    return {"ids": ids, "vecs": vecs, "faiss": faiss_index, "normalize": do_norm, "emb_map": emb_map}

def prf_vector_weighted(seed_ids, emb_map, weights=None, topm=50):
    """Compute a weighted PRF centroid from the top-m seed IDs.

    Inputs:
      seed_ids (list[str]): Seed document IDs.
      emb_map (dict[str, np.ndarray]): Mapping from ID to embedding.
      weights (list[float] | None): Optional weights (default = 1/(rank+1)).
      topm (int): Number of top seeds to use.
    Returns: np.ndarray | None: L2-normalised centroid, or None if any seed is missing.
    """
    if not seed_ids:
        return None

    vecs = []
    m = min(len(seed_ids), int(topm))
    for i, sid in enumerate(seed_ids[:m]):
        # try both string and original key, but avoid `or` on arrays
        e = emb_map.get(str(sid), None)
        if e is None:
            e = emb_map.get(sid, None)
        if e is None:
            continue

        w = 1.0 / (i + 1) if weights is None else float(weights[i])
        vecs.append(w * np.asarray(e, dtype=np.float32))

    if not vecs:
        return None

    v = np.sum(vecs, axis=0).astype(np.float32)
    n = np.linalg.norm(v) + 1e-9
    return v / n

def dense_search(vec, dense, topk=400, dense_sim_min=0.15):
    """Run nearest-neighbour search on dense vectors (FAISS or NumPy).

    Inputs:
      vec (np.ndarray): L2-normalised query vector.
      dense (dict): Output from `load_dense_artifacts`.
      topk (int): Number of neighbours to return.
      dense_sim_min (float): Minimum similarity (inner product) threshold.

    Returns: list[str]: Unique document IDs in similarity order.
    """
    if vec is None or dense is None:
        return []

    # ensure query is L2-normalized
    q = vec
    qn = np.linalg.norm(q)
    if not np.isfinite(qn) or qn < 1e-9:
        return []
    if not np.isclose(qn, 1.0, atol=1e-3):
        q = q / (qn + 1e-9)

    # FAISS path
    if dense.get("faiss") is not None:
        D, I = dense["faiss"].search(q[None, :], int(topk))
        idxs, sims = I[0], D[0]
        out = []
        for i, s in zip(idxs, sims):
            if i < 0:
                continue
            if s >= float(dense_sim_min):
                out.append(str(dense["ids"][int(i)]))
        # dedup preserve order
        seen, deduped = set(), []
        for x in out:
            if x not in seen:
                deduped.append(x); seen.add(x)
        return deduped

    # NumPy fallback (inner product over corpus)
    sims = dense["vecs"].dot(q)
    order = np.argsort(-sims)[:int(topk)]
    out = [str(dense["ids"][int(i)]) for i in order if sims[int(i)] >= float(dense_sim_min)]
    seen, deduped = set(), []
    for x in out:
        if x not in seen:
            deduped.append(x); seen.add(x)
    return deduped


# --- Fusion / dedup -----------------------------------------------------------

def rrf_fuse(list_a, list_b, rrf_k=30):
    """Combine two ranked lists using Reciprocal Rank Fusion (RRF).

    Returns: list[str]: Fused ranking, sorted from highest to lowest score.
    """

    pos = {}
    for i, did in enumerate(list_a):
        pos.setdefault(str(did), []).append(i)
    for i, did in enumerate(list_b):
        pos.setdefault(str(did), []).append(i)
    scores = []
    for did, ranks in pos.items():
        s = sum(1.0/(rrf_k + (r+1)) for r in ranks)
        scores.append((did, s))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [did for did,_ in scores]

def dedup_preserve_order(ids):
    """Deduplicate while preserving the first occurrence order."""
    seen, out = set(), []
    for d in ids:
        sd = str(d)
        if sd in seen: continue
        seen.add(sd); out.append(sd)
    return out


# --- Reranker (public helper) -------------------------------------------------
def apply_reranker(qtext, candidate_ids, cfg, docs_path, max_chars=700):
    """
    Reorder `candidate_ids` using the configured reranker.
    - Returns a list of doc IDs in descending relevance.
    - Falls back to the original order if the API is disabled/unavailable.

    Requires:
      cfg["retrieve"]["rerank"] = {
        "enabled": true,
        "provider": "together",
        "model": "mixedbread-ai/Mxbai-Rerank-Large-V2",
        "top_n": 120
      }
      and TOGETHER_API_KEY in env for provider="together".
    """
    rer = ((cfg.get("retrieve", {}) or {}).get("rerank", {}) or {})
    if not rer.get("enabled", False) or not candidate_ids:
        return list(candidate_ids)

    provider = str(rer.get("provider", "together")).lower()
    model    = str(rer.get("model", "mixedbread-ai/Mxbai-Rerank-Large-V2"))
    top_n    = int(rer.get("top_n", 120)) or len(candidate_ids)

    # Fetch snippets for candidates
    try:
        id2txt = _fetch_snippets_batch(docs_path, candidate_ids, max_chars=max_chars)
    except Exception:
        # If fetching fails, keep original order
        return list(candidate_ids)

    # Filter out empty/too-short docs; keep an index map back to IDs
    mins = int((cfg.get("retrieve", {}) or {}).get("min_snippet_len", 80))
    docs = []
    id_order = []
    for did in candidate_ids:
        txt = (id2txt.get(str(did)) or "").strip()
        if len(txt) >= mins:
            docs.append(txt)
            id_order.append(str(did))

    if not docs:
        return list(candidate_ids)

    # Call provider
    try:
        if provider == "together":
            import os, time, requests
            url = "https://api.together.xyz/v1/rerank"
            key = os.environ.get("TOGETHER_API_KEY", "").strip()
            if not key:
                # No key -> skip
                return list(candidate_ids)
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "query": qtext,
                "documents": docs,          # list[str]
                "top_n": min(top_n, len(docs)),
            }

            res = _retry_post(url, headers, payload, timeout=60, retries=3, backoff=1.8, ok_503_coldstart=True)
            # expected shape: {"results": [{"index": i, "relevance_score": s}, ...], ...}
            results = (res or {}).get("results") or (res or {}).get("data") or []
            scores = {}
            for it in results:
                # support multiple shapes
                idx = it.get("index", it.get("document_index", it.get("idx")))
                sc  = it.get("relevance_score", it.get("score", it.get("relevance", 0.0)))
                if idx is not None:
                    try:
                        scores[int(idx)] = float(sc)
                    except Exception:
                        pass

            # Build reranked order for the filtered subset
            ranked_local_idxs = sorted(range(len(docs)), key=lambda i: scores.get(i, 0.0), reverse=True)
            reranked_subset = [id_order[i] for i in ranked_local_idxs]

            # Append any dropped/too-short docs after the reranked subset, preserving original order
            dropped = [str(did) for did in candidate_ids if str(did) not in id_order]
            out = reranked_subset + dropped
            # Dedup
            seen, dedup = set(), []
            for d in out:
                if d not in seen:
                    seen.add(d); dedup.append(d)
            return dedup

        else:
            # Unknown provider -> no-op
            return list(candidate_ids)

    except Exception:
        # Any failure -> safe fallback
        return list(candidate_ids)
    

# --- Keyword vote distribution (non-uniform, no-API)-------------------------------

def _fetch_snippets(documents_path, ids, max_chars=700):
    return _fetch_snippets_batch(documents_path, ids, max_chars=max_chars)


_STOPWORDS = {
    "a","an","the","and","or","but","if","then","of","in","on","at","for","to","from","with","without",
    "by","as","is","are","was","were","be","being","been","it","this","that","these","those",
    "not","no","yes","much","more","less","very","somewhat","some","all","any","many","few","lot","lots"
}

_word_re = re.compile(r"[A-Za-z][A-Za-z\-']+")

def _tokenize(s: str):
    return [t.lower() for t in _word_re.findall(s or "")]

def _unique_terms_per_option(options):
    """
    Build a set of 'distinctive' terms per option:
    keep tokens that appear in one option text but not (or much less) in the others.
    """
    bags = [set(_tokenize(opt)) - _STOPWORDS for opt in options]
    uniq = []
    for i, bag in enumerate(bags):
        others = set().union(*[bags[j] for j in range(len(bags)) if j != i])
        keep = {w for w in bag if w not in others and len(w) >= 3}
        # If nothing distinctive, relax: prefer mid-length tokens over 3 chars
        if not keep:
            keep = {w for w in bag if len(w) >= 4}
        # If still empty, take last 1–2 non-stopword tokens
        if not keep:
            tail = [w for w in list(bag) if w not in _STOPWORDS]
            keep = set(tail[-2:]) if tail else set()
        uniq.append(keep)
    return uniq

def get_patterns_for_options(options, cfg):
    """
    1) Use lexicon regexes if provided (and option text matches entries).
    2) Otherwise build discriminative regexes from option text itself.
    3) Add a few special-case helpers for very common scales (yes/no).
    """
    pats = {opt: [] for opt in options}
    lex = ((cfg.get("predict", {}) or {}).get("lexicons", {}) or {})

    # Collect regexes from lexicon blocks that explicitly have the option key
    found_any = False
    for block in lex.values():
        if isinstance(block, dict):
            for opt in options:
                for p in block.get(opt, []):
                    try:
                        pats[opt].append(re.compile(p, re.I | re.M | re.U))
                        found_any = True
                    except Exception:
                        pass

    # Discriminative fall-back if no lexicon help
    if not found_any:
        uniq = _unique_terms_per_option(options)
        for opt, keep in zip(options, uniq):
            if keep:
                pat = r"\b(" + "|".join(map(re.escape, sorted(keep))) + r")\b"
                pats[opt].append(re.compile(pat, re.I | re.M | re.U))

    # Lightweight special cases
    lowered = [o.strip().lower() for o in options]
    if set(lowered) == {"yes", "no"}:
        pats[options[0]].append(re.compile(r"\b(yes|agree|support|there\s+is|exists?)\b", re.I))
        pats[options[1]].append(re.compile(r"\b(no|not|never|none|does\s+not|do\s+not|there\s+is\s+no)\b", re.I))

    return pats

def _score_text_against_options(text, opt_patterns):
    scores = {opt: 0.0 for opt in opt_patterns}
    if not text:
        return scores
    for opt, regs in opt_patterns.items():
        for rgx in regs:
            # count hits (frequency)
            scores[opt] += sum(1.0 for _ in rgx.finditer(text))
    return scores

def keyword_vote_distribution(
    question, options, supports, docs_path,
    top_docs=18, alpha=0.1, temperature=0.85, min_evidence=1e-6, cfg=None):
    """Estimate option probabilities using pattern votes from top support docs.

    Steps:
        - Build regex patterns for each option (lexicon > discriminative terms)
        - Add a small prior from the question text
        - Score top snippets with position and decay weighting
        - Apply temperature and smoothing, then normalise to probabilities

    Inputs:
        question (str): The question text.
        options (list[str]): List of answer options.
        supports (list[str]): Support document snippets.
        docs_path (str): Path to documents.
        top_docs (int): Number of top supports to use.
        alpha (float): Additive smoothing factor.
        temperature (float): Adjusts sharpness (0<τ≤1 sharpens).
        min_evidence (float): Floor before normalisation.
        cfg (dict | None): Optional config for lexicons or settings.

    Returns: dict[str, float]: {option: probability}, summing to 1.0.
    """

    # patterns
    opt_pats = get_patterns_for_options(options, cfg)

    # votes container
    votes = {opt: 0.0 for opt in options}

    # seed a tiny prior from the question text so we avoid pure-uniform
    seed_w = 0.25
    q_hits = _score_text_against_options(question or "", opt_pats)
    for opt, s in q_hits.items():
        votes[opt] += seed_w * float(s)

    # scan top supporting docs
    use_ids = supports[:top_docs]
    id2txt = _fetch_snippets(docs_path, use_ids, max_chars=700)  

    for rank, did in enumerate(use_ids):
        w = 1.0 / (rank + 1)  # harmonic decay
        ds = _score_text_against_options(id2txt.get(str(did), ""), opt_pats)
        total = sum(ds.values())
        if total < 1:  # be lenient; count single hits
            continue
        for opt, s in ds.items():
            votes[opt] += w * float(s)
   
    # turn raw votes into a smoothed softmax distribution
    evidence = sum(max(0.0, v) for v in votes.values())
    k = max(1, len(options))
    if evidence <= min_evidence:
        # nothing convincing found -> uniform
        u = 1.0 / k
        return {opt: u for opt in options}

    vmax = max(votes.values())
    denom = max(1e-6, float(temperature))
    exps = {opt: math.exp((votes[opt] - vmax) / denom) for opt in options}
    Z = sum(exps.values()) or 1.0
    soft = {opt: exps[opt] / Z for opt in options}

    lam = float(alpha) / (float(alpha) + evidence)
    uniform = 1.0 / k
    sm = {opt: lam * uniform + (1.0 - lam) * soft[opt] for opt in options}

    z = sum(sm.values()) or 1.0
    out = {opt: sm[opt] / z for opt in options}
    
    return out


# --- Together API helpers -----------------------------------------------------

def _together_chat(model, messages, temperature=0.0, max_tokens=64, timeout=45):
    """Call the Together Chat Completion API and return the text reply."""
    key = os.environ.get("TOGETHER_API_KEY")
    if not key:
        raise RuntimeError("TOGETHER_API_KEY not set")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": float(temperature), "max_tokens": int(max_tokens)}
    out = _retry_post("https://api.together.xyz/v1/chat/completions", headers, payload, timeout=timeout, retries=3, backoff=1.8)
    return (out.get("choices") or [{}])[0].get("message", {}).get("content", "")

def together_zero_shot_distribution(options, supports, docs_path, top_docs=10, model=None):
    """Estimate option probabilities using Together’s zero-shot classification.

    Inputs:
        options (list[str]): List of answer options.
        supports (list[str]): Candidate document IDs.
        docs_path (str): Path to the corpus file.
        top_docs (int): Number of top supports to check.
        model (str | None): Together model name (default = Llama-3-8B-Lite).

    Returns:
        dict[str, float]: Option probabilities that sum to 1.0.
    """
    if model is None:
        model = "meta-llama/Meta-Llama-3-8B-Instruct-Lite"
    id2txt = _fetch_snippets_batch(docs_path, supports[:top_docs], max_chars=400)
    votes = {opt: 0.0 for opt in options}

    sys_prompt = (
        "You are a careful classifier. Given a document snippet and a fixed list of options, "
        "return a JSON object mapping each option to a probability in [0,1] that sums to 1. "
        "Use only the evidence in the snippet. Output only JSON."
    )

    for rank, did in enumerate(supports[:top_docs]):
        txt = id2txt.get(str(did), "")
        if len(txt) < 200:
            continue
        w = 1.0 / (rank + 1)
        user_prompt = {
            "role": "user",
            "content": (
                f"Options: {options}\n"
                f"Snippet:\n{txt}\n"
                "Respond with a JSON mapping options to probabilities."
            )
        }
        try:
            out = _together_chat(model, [{"role": "system", "content": sys_prompt}, user_prompt],
                                 max_tokens=96, temperature=0.0)
            dist = _safe_json(out) or {}
        except Exception as e:
            print(f"[Together] zero-shot error: {e}")
            dist = {}
        for opt in options:
            p = float(dist.get(opt, 0.0))
            if p >= 0.0:
                votes[opt] += w * p

    Z = sum(votes.values()) or 1.0
    return {k: votes[k] / Z for k in options}

# --- Together rerank ----------------------------------------------------------
_SESSION = requests.Session()

def together_rerank(query_text, doc_ids, docs_path, topk=120, model=None):
    """Rerank candidate documents for a query using Together’s rerank API.

    Inputs:
        query_text (str): The search query.
        doc_ids (list[str]): Candidate document IDs to rerank.
        docs_path (str): Path to the documents file.
        topk (int): Number of top candidates to rerank.
        model (str | None): Rerank model (default = Mixedbread-Large-V2).

    Returns:
        list[str]: Reranked list of document IDs (others follow unchanged).
    """
    
    model = model or "mixedbread-ai/Mxbai-Rerank-Large-V2"
    key = os.environ.get("TOGETHER_API_KEY")

    # early exits consistent with original intent
    if not key or not doc_ids:
        return doc_ids

    # ---- slice early to avoid unnecessary I/O) ----
    use_ids = doc_ids[:min(topk, len(doc_ids))]
    wanted = set(map(str, use_ids))

    # ---- batch fetch snippets in one pass over the JSONL) ----
    def _first_nonempty_text(obj):
        # tolerate different corpora field names
        for k in ("text", "content", "post_content", "body", "description", "title"):
            v = obj.get(k)
            if v:
                return str(v)
        return ""

    id2txt = {}
    try:
        with open(docs_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                oid = str(obj.get("id"))
                if oid in wanted and oid not in id2txt:
                    txt = _first_nonempty_text(obj)
                    if txt:
                        id2txt[oid] = txt[:400]  # keep payload small; good for rerank quality/speed
                        if len(id2txt) == len(wanted):
                            break
    except FileNotFoundError:
        # if docs file missing, just skip rerank
        return doc_ids

    # preserve order; drop empties
    pairs = []
    for d in use_ids:
        t = (id2txt.get(str(d), "") or "").strip()
        if t:
            pairs.append((d, t))

    # not enough text to justify rerank
    if len(pairs) < 2:
        return doc_ids

    doc_ids_clean = [d for d, _ in pairs]
    docs_payload  = [t for _, t in pairs]
    q = (query_text or "").strip()[:512]

    # ---- call Together rerank ----
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": model, "query": q, "documents": docs_payload}

    try:
        # prefer a shorter timeout to avoid hanging
        r = _SESSION.post("https://api.together.xyz/v1/rerank",
                  headers=headers, json=payload, timeout=20)
        r.raise_for_status()
        data = r.json()

        # Accept several possible shapes:
        # 1) {"data": [{"index": int, ...}, ...]}
        # 2) {"results": [{"index": int, ...}, ...]}
        # 3) {"rerankings": [{"index": int, ...}, ...]}
        candidates = data.get("data") or data.get("results") or data.get("rerankings") or []

        # Fallback: if only scores exist, sort by score desc while keeping index
        order = []
        if candidates and isinstance(candidates, list):
            # normalize to (index, score) tuples when possible
            normalized = []
            for it in candidates:
                if isinstance(it, dict):
                    idx = it.get("index")
                    sc  = it.get("relevance_score") or it.get("score")
                    if isinstance(idx, int):
                        normalized.append((idx, sc))
            if normalized:
                # sort by score desc if scores present, otherwise by given order
                if any(sc is not None for _, sc in normalized):
                    normalized.sort(key=lambda x: (float("-inf") if x[1] is None else x[1]), reverse=True)
                else:
                    # keep API order
                    pass
                for idx, _ in normalized:
                    if 0 <= idx < len(doc_ids_clean):
                        order.append(doc_ids_clean[idx])

        # If API didn't return indices (unlikely), keep original slice order.
        if not order:
            order = doc_ids_clean

        # Map back into the *original* list:
        # We return the reranked subset first, followed by untouched remainder
        seen = set(order)
        tail = [d for d in doc_ids if d not in seen]
        return order + tail

    except Exception:
        # On any failure, keep original ordering to be safe
        return doc_ids


# no-op: allow any model id from config
def _ensure_allowed_model(model_name: str):
    return


# --- Router -------------------------------------------------------------------
def zero_shot_distribution_router(options, supports, docs_path, top_docs, cfg):
    """Zero-shot distribution using Together; uniform fallback on error."""
    # Uniform fallback prepared up front
    n = max(1, len(options))
    uniform = {opt: 1.0 / n for opt in options}

    # Read Together config (model override optional)
    tcfg  = (cfg.get("predict", {}).get("together", {}) or {})
    model = tcfg.get("model", "meta-llama/Meta-Llama-3-8B-Instruct-Lite")

    # Guard: if no API key, don't even try the call
    if not os.environ.get("TOGETHER_API_KEY"):
        print("[ZS] TOGETHER_API_KEY not set. Returning uniform.")
        return uniform

    try:
        return together_zero_shot_distribution(
            options, supports, docs_path, top_docs=top_docs, model=model
        )
    except Exception as e:
        print(f"[ZS] Together failed: {e}. Returning uniform.")
        return uniform


# --- Main run (extrinsic) -----------------------------------------------------
def run(cfg):
    # documents path
    mode = cfg.get("mode", "mini")
    data_mode = (cfg.get("data", {}).get(mode, {}) or {})
    docs_path = data_mode.get("documents_path")
    if not docs_path:
        raise ValueError("[Config] documents_path missing for mode={}".format(mode))

    # Ensure we know which IDs exist in corpus (for supports validation/padding)
    CORPUS_IDS = load_corpus_ids(docs_path)  # <- helper from earlier

    # Rerank config
    rr_cfg   = (cfg.get("retrieve", {}) or {}).get("rerank", {}) or {}
    rr_model = rr_cfg.get("model", "mixedbread-ai/Mxbai-Rerank-Large-V2")
    rr_top_n = int(rr_cfg.get("top_n", 120))
    if rr_cfg.get("enabled", False) and not os.environ.get("TOGETHER_API_KEY"):
        print("[Guard] retrieve.rerank.enabled=True but TOGETHER_API_KEY is not set.")
    
    global cfg_field_B
    cfg_field_B = (cfg.get("index", {}) or {}).get("sparse", {}).get("field_B") or {}
    
    # Open sparse index
    ix_dir = (cfg["index"]["sparse"]["dir_mini"] if mode == "mini"
              else cfg["index"]["sparse"]["dir_full"])
    if not os.path.isdir(ix_dir):
        raise FileNotFoundError(f"[Sparse] Index directory not found: {ix_dir}. Did you run `python -m index.build`?")
    ix = index.open_dir(ix_dir)

    # Dense artifacts
    dense = load_dense_artifacts(cfg)  # <- our dense loader returns {ids, vecs, faiss, emb_map, ...}

    # Load questions
    qpath = data_mode.get("questions_path")
    if not qpath:
        raise ValueError(f"[Config] questions_path missing for mode={mode}")
    questions = load_questions(qpath)

    # Config knobs for retrieval
    rcfg          = (cfg.get("retrieve", {}) or {})
    bm25_topk     = int(rcfg.get("bm25_topk", 200))
    dense_topk    = int(rcfg.get("dense_topk", 400))
    rrf_k         = int((rcfg.get("fusion", {}) or {}).get("rrf_k", 30))
    keep_top_pct  = int(rcfg.get("bm25_keep_top_pct", 100))
    precise_min   = int(rcfg.get("precise_min", 120))
    prf_topm      = int(rcfg.get("prf_topm", 50))
    dense_sim_min = float(rcfg.get("dense_sim_min", 0.15))

    # BM25 params
    bm25_k1 = float(cfg["index"]["sparse"]["bm25"]["k1"])
    bm25_b  = float(cfg["index"]["sparse"]["bm25"]["b"])

    # Supports config
    scfg       = (rcfg.get("supports", {}) or {})
    target_k   = int(scfg.get("target_k", 100))
    pad_from   = str(scfg.get("pad_from", "fusion")).lower()

    start = time.time()
    bm25_hits_list, entropy_list = [], []
    out_rows = []

    for q in questions:
        query_text = q["question"]
        options    = q["options"]

        # BM25 (with optional option-expansion controlled by cfg)
        qnorm = normalize_query(query_text, ascii_only=False)
        qnorm = maybe_expand_query(qnorm, options, cfg)

        t0 = time.time()
        bm25_ids = retrieve_ids(
            ix, qnorm,
            topk=bm25_topk, k1=bm25_k1, b=bm25_b,
            keep_top_pct=keep_top_pct, precise_min=precise_min
        )
        print(f"[Timer] BM25 took {time.time()-t0:.3f}s; hits={len(bm25_ids)}")
        bm25_hits_list.append(len(bm25_ids))

        # Dense + RRF fusion
        ids = bm25_ids  # default
        dense_ids = []
        if dense is not None:
            emb_map = dense.get("emb_map") or {}
            if emb_map and bm25_ids:
                m = min(len(bm25_ids), prf_topm)
                weights = [1.0 / (i + 1) for i in range(m)]
                centroid = prf_vector_weighted(bm25_ids[:m], emb_map, weights=weights, topm=m)
                if centroid is not None:
                    dense_ids = dense_search(
                        centroid, dense,
                        topk=dense_topk, dense_sim_min=dense_sim_min
                    )

            fused = rrf_fuse(bm25_ids, dense_ids, rrf_k=rrf_k)
            ids = dedup_preserve_order(fused)
        else:
            ids = bm25_ids

        # Rerank the *fused* head
        t1 = time.time()
        if rr_cfg.get("enabled", False) and ids:
            head_n = min(rr_top_n, len(ids))
            head, tail = ids[:head_n], ids[head_n:]
            reranked_head = together_rerank(
                query_text, head, docs_path,
                topk=head_n, model=rr_model
            )
            ids = reranked_head + tail
            print(f"[Timer] Rerank (on fused) took {time.time()-t1:.3f}s")
        else:
            print(f"[Timer] Rerank skipped; {time.time()-t1:.3f}s")
            
        
        if not ids:
            # fall back to bm25_ids to avoid empty supports in extreme cases
            ids = bm25_ids[:]  # make a shallow copy
            
        # Freeze the list used for prediction (keep fused + reranked for JS)
        ids_pred = ids[:]

        # Build exactly target_k supports (prefer BM25 for MAP)
        if pad_from == "bm25":
            pad_sources = [bm25_ids, dense_ids]
            primary_for_supports = bm25_ids
        
        elif pad_from == "dense":
            pad_sources = [dense_ids, bm25_ids]
            primary_for_supports = dense_ids or bm25_ids
        
        else:  # "fusion" or anything else
            pad_sources = [bm25_ids, dense_ids]
            primary_for_supports = bm25_ids  # <- prefer BM25 for MAP
        
        supports_ids = build_supports(primary_ids=primary_for_supports,
                                      target_k=target_k,
                                      pad_sources=pad_sources,
                                      corpus_ids=CORPUS_IDS
                                      )

        # Distribution: compute using ids_pred (fused + reranked) to keep JS
        pcfg        = (cfg.get("predict", {}) or {})
        alpha       = float(pcfg.get("smoothing_alpha", 0.0))
        temperature = float(pcfg.get("temperature", 0.85))
        top_docs_for_vote = int(pcfg.get("top_docs_for_vote", 12))
        method      = str(pcfg.get("method", "keyword_vote"))

        if method == "uniform":
            n = max(1, len(options))
            dist = {opt: 1.0 / n for opt in options}

        elif method == "keyword_vote":
            dist = keyword_vote_distribution(
                query_text, options, ids_pred, docs_path,
                top_docs=top_docs_for_vote, alpha=alpha, temperature=temperature, cfg=cfg
                )


        elif method == "together_zero_shot":
            dist = zero_shot_distribution_router(
                options, ids_pred, docs_path, top_docs_for_vote, cfg=cfg
                )

        elif method == "blend_zs_keyword":
            # 1.keyword-vote
            kv = keyword_vote_distribution(query_text, options, ids_pred, docs_path,
                                top_docs=top_docs_for_vote, alpha=alpha, temperature=temperature, cfg=cfg
                                )

            # 2.zero-shot via router
            try:
                zs = zero_shot_distribution_router(options, ids_pred, docs_path, 
                                                   top_docs_for_vote, cfg)
            except Exception as e:
                print(f"[ZS] blend route failed: {e}")
                zs = {opt: 1.0 / max(1, len(options)) for opt in options}

            # blend
            beta = float(pcfg.get("blend_beta", 0.6))
            if beta < 0.0: beta = 0.0
            if beta > 1.0: beta = 1.0
            dist = {}
            for opt in options:
                p_zs = float(zs.get(opt, 0.0))
                p_kv = float(kv.get(opt, 0.0))
                dist[opt] = beta * p_zs + (1.0 - beta) * p_kv

            # renormalise (and uniform fallback if degenerate)
            Z = sum(dist.values())
            if Z <= 0.0:
                u = 1.0 / max(1, len(options))
                dist = {opt: u for opt in options}
            else:
                dist = {k: v / Z for k, v in dist.items()}


        else:
            print(f"[Warn] Unknown predict.method='{method}', falling back to uniform.")
            # Fallback to uniform
            n = max(1, len(options))
            dist = {opt: 1.0 / n for opt in options}


        # ensure valid probs
        Zsum = sum(dist.values())
        if Zsum <= 0:
            n = max(1, len(options))
            dist = {o: 1.0 / n for o in options}
        elif abs(Zsum - 1.0) > 1e-8:
            dist = {k: v / Zsum for k, v in dist.items()}

        # entropy (debug)
        entropy = -sum(p*math.log2(p) for p in dist.values() if p > 0)
        entropy_list.append(entropy)

        out_rows.append({
            "question": query_text,
            "distribution": json.dumps(
                dist,
                ensure_ascii=bool((cfg.get("run", {}) or {}).get("extrinsic", {}).get("ascii_only", True))
            ),
            "supports": json.dumps(
                supports_ids,
                ensure_ascii=bool((cfg.get("run", {}) or {}).get("extrinsic", {}).get("ascii_only", True))
            ),
        })

    # Write CSV
    out_csv = cfg["run"]["extrinsic"]["output_csv"]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "distribution", "supports"])
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"[Run] Wrote {len(out_rows)} rows to {out_csv} in {time.time()-start:.2f}s")


# --- CLI ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the MAS retrieval and prediction pipeline.")
    parser.add_argument(
        "--mode",
        choices=["mini", "full", "final_submission"],
        help="Override mode in config.yaml (mini|full|final_submission)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML (default: config.yaml)",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Together API key (optional; overrides environment variable)",
    )
    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Apply CLI mode override (if provided)
    if args.mode:
        cfg["mode"] = args.mode

    # Apply API key from CLI if provided
    if args.api_key:
        os.environ["TOGETHER_API_KEY"] = args.api_key

    run(cfg)