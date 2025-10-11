# mas_survey/run.py
import os, json, csv, yaml, argparse
import numpy as np
import re
from whoosh import index, scoring
from whoosh.qparser import MultifieldParser, OrGroup
from whoosh.query import Every, Or, Term 
try:
    import faiss
except Exception:
    faiss = None
    
import time, math

try:
    from transformers import AutoTokenizer, pipeline
except Exception:
    pipeline = None

    

def normalize_query(text: str) -> str:
    # unify whitespace & punctuation; strip weird quotes/dashes
    t = re.sub(r"[“”]", '"', text)
    t = re.sub(r"[’–—]", "-", t)
    t = re.sub(r"[^A-Za-z0-9\s\-\"']", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def maybe_expand_query(text: str, options, cfg) -> str:
    if not (cfg.get("retrieve", {}).get("query", {}).get("expand_with_options", False)):
        return text
    # Simple expansion: append option labels to increase lexical overlap
    return f'{text} {" ".join(options)}'


PRECISE_FIELDS = ["title", "description"]
WIDE_FIELDS    = ["title", "description", "post_content", "content"]
PRECISE_MIN    = 150  # if we get at least this many from precise fields, we stop

# --- Simple stance via keyword vote (non-API)---

def _canon(opts):
    return tuple(sorted(o.strip().lower() for o in opts))

SCHEMAS = {
    _canon(["A great deal","A fair amount","Some","Not too much","Nothing at all"]): "likert_5_commonness",
    _canon(["Making things better","Making things worse","Not having much effect"]): "effect_3",
    _canon(["Yes","No"]): "yes_no",
    _canon(["Top priority","Some priority","No priority"]): "priority_3",
    _canon(["Very concerned","Somewhat concerned","Not very concerned","Not at all concerned"]): "concern_4",
    _canon(["Bring people joy","Provide mental stimulation","Provide stress relief","Help improve cognitive skills","Create a feeling of community"]): "videogame_benefits_5",
    _canon(["Immigrants in our country today should adopt American customs and way of life",
            "Immigrants in our country today should be able to hold on to the customs and way of life of their home country"]): "immigrants_customs_2",
    _canon(["Cut into rectangles","Cut into triangles","Whole and uncut"]): "pizza_cut_3",
    _canon(["Had a sudden feeling of connection with something from beyond this world",
            "Had a strong feeling that someone who has passed away was communicating with you from beyond this world",
            "Believe that spirits or unseen spiritual forces exist and have personally encountered one"]): "spirituality_3",
}

def get_patterns_for_options(options, cfg):
    # choose a lexicon based on the exact option set
    lexicons = ((cfg.get("predict", {}) or {}).get("lexicons", {}) or {})
    key = SCHEMAS.get(_canon(options))
    if key and key in lexicons:
        return {opt: [re.compile(p, re.I) for p in lexicons[key].get(opt, [])] for opt in options}

    # fallback: derive lightweight patterns from option words
    pats = {}
    for opt in options:
        toks = [t for t in re.findall(r"[A-Za-z]+", opt.lower()) if len(t) >= 3]
        keep = [t for t in toks if t not in {"very","somewhat","not","much","more","less","than","with","into","and","the","for","from"}]
        if not keep: keep = toks[-2:] if len(toks) >= 2 else toks
        pats[opt] = [re.compile(r"\b(" + "|".join(map(re.escape, keep)) + r")\b", re.I)] if keep else []
    return pats


_DOC_CACHE = {}

def _fetch_snippets(docs_path, doc_ids, max_chars=800):
    want = [str(d) for d in doc_ids if str(d) not in _DOC_CACHE]
    if want:
        want_set = set(want)
        with open(docs_path, "r", encoding="utf-8") as f:
            for line in f:
                if not want_set: break
                d = json.loads(line)
                did = str(d.get("id"))
                if did in want_set:
                    title = d.get("title","") or ""
                    desc  = d.get("description","") or ""
                    pc    = d.get("post_content","") or ""
                    content = (d.get("content","") or "")[:max_chars]
                    _DOC_CACHE[did] = " ".join([title, desc, pc, content])
                    want_set.remove(did)
    return {str(did): _DOC_CACHE.get(str(did), "") for did in doc_ids}

def _score_text_against_options(text, opt_patterns):
    scores = {opt: 0.0 for opt in opt_patterns}
    if not text: return scores
    for opt, regs in opt_patterns.items():
        for rgx in regs:
            for _ in rgx.finditer(text):
                scores[opt] += 1.0
    return scores


def keyword_vote_distribution(question, options, supports, docs_path,
    top_docs=18, alpha=0.1, temperature=0.85, min_evidence=1e-6, cfg=None):

    opt_pats = get_patterns_for_options(options, cfg)
    use_ids = supports[:top_docs]
    id2txt = _fetch_snippets(docs_path, use_ids, max_chars=700)  # a bit more context

    # Harmonic rank weights (unnormalised) to emphasise head docs
    votes = {opt: 0.0 for opt in options}
    for rank, did in enumerate(use_ids):
        w = 1.0 / (rank + 1)
        ds = _score_text_against_options(id2txt.get(str(did), ""), opt_pats)
        total = sum(ds.values())
        if total < 2:
            continue
        for opt, s in ds.items():
            votes[opt] += w * s

    evidence = sum(max(0.0, v) for v in votes.values())
    k = max(1, len(options))
    if evidence <= min_evidence:
        u = 1.0 / k
        return {opt: u for opt in options}

    vmax = max(votes.values())
    denom = max(1e-6, temperature)
    exps = {opt: math.exp((votes[opt] - vmax) / denom) for opt in options}
    Z = sum(exps.values()) or 1.0
    soft = {opt: exps[opt] / Z for opt in options}

    lam = alpha / (alpha + evidence)
    uniform = 1.0 / k
    sm = {opt: lam * uniform + (1.0 - lam) * soft[opt] for opt in options}

    z = sum(sm.values()) or 1.0
    return {opt: sm[opt] / z for opt in options}

_ZS_PIPE = None
def zero_shot_distribution(options, supports, docs_path, top_docs=12):
    global _ZS_PIPE
    if pipeline is None:
        raise RuntimeError("transformers not installed")
    if _ZS_PIPE is None:
        model_id = "typeform/distilbert-base-uncased-mnli"
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=False)  # <-- key change
        print("[ZS] tokenizer fast? ->", getattr(tok, "is_fast", None))
        _ZS_PIPE = pipeline("zero-shot-classification", model=model_id,
                            tokenizer=tok, device=-1, truncation=True,
                            )

    id2txt = _fetch_snippets(docs_path, supports[:top_docs], max_chars=800)
    labels = options
    votes = {opt: 0.0 for opt in labels}
    for rank, did in enumerate(supports[:top_docs]):
        w = 1.0 / (rank + 1)
        txt = id2txt.get(str(did), "")
        if len(txt) < 200:
            continue
        out = _ZS_PIPE(txt, candidate_labels=labels, multi_label=False)
        sc = dict(zip(out["labels"], out["scores"]))
        for opt in labels:
            votes[opt] += w * sc.get(opt, 0.0)

    # softmax normalisation
    mx = max(votes.values()) if votes else 0.0
    ex = {k: math.exp(v - mx) for k, v in votes.items()}
    Z = sum(ex.values()) or 1.0
    return {k: ex[k] / Z for k in votes}


def _ids_with_tail_trim(hits, keep_top_pct=25):
    """
    Keep only the top X% by BM25 score (preserving original order).
    If X=100, returns all hits. Never returns empty if hits is non-empty.
    """
    # clamp to [1, 100]
    try:
        kp = float(keep_top_pct)
    except Exception:
        kp = 25.0
    kp = max(1.0, min(100.0, kp))

    # Collect scores
    scores = [h.score for h in hits]
    if not scores:
        # No hits at all -> empty list
        return []

    # e.g., kp=25 -> percentile at 75 -> keep scores >= P75 (top 25%)
    cutoff = np.percentile(scores, 100.0 - kp)

    # Preserve original hit order while filtering
    ids = [h["id"] for h in hits if h.score >= cutoff]

    # Guard: if percentile math filtered everything (e.g., identical low scores),
    # fall back to returning all ids
    return ids or [h["id"] for h in hits]


def _search_fields(ix, text, fields, k, k1, b, fieldboosts=None, keep_top_pct=100):
    """
    Run a multifield BM25F search and return trimmed ids according to keep_top_pct.
    """
    if fieldboosts is None:
        fieldboosts = {"title": 3.0, "description": 2.0}

    qp = MultifieldParser(fields, schema=ix.schema, group=OrGroup.factory(0.9),
                          fieldboosts=fieldboosts)
    qtxt = re.sub(r"[^A-Za-z0-9]+", " ", text).strip()
    try:
        q = qp.parse(qtxt)
    except Exception:
        # fallback: simple OR over ≥4-char terms
        terms = [t for t in qtxt.lower().split() if len(t) >= 4]
        q = Or([Term(fn, t) for fn in fields for t in terms]) if terms else Every(fields[-1])

    with ix.searcher(weighting=scoring.BM25F(k1=k1, B=b)) as s:
        hits = s.search(q, limit=k)
        # use the parameter, don't hardcode 100
        return _ids_with_tail_trim(hits, keep_top_pct=keep_top_pct)


def retrieve_ids(ix, query_text, k, k1, b, keep_top_pct=25, precise_min=150):
    """
    Two-stage retrieval: precise fields first; if not enough, widen to long fields.
    Trims both stages by keep_top_pct.
    """
    # Stage 1: precise (title/description only)
    ids1 = _search_fields(
        ix, query_text, PRECISE_FIELDS, k, k1, b,
        fieldboosts={"title": 3.0, "description": 2.0},
        keep_top_pct=keep_top_pct
    )
    if len(ids1) >= precise_min:
        return ids1

    # Stage 2: widen to include longer fields, plus a min-should-match safety net
    fields = WIDE_FIELDS
    qp = MultifieldParser(fields, schema=ix.schema, group=OrGroup.factory(0.9),
                          fieldboosts={"title": 3.0, "description": 2.0, "post_content": 1.0, "content": 0.6})
    qtxt = re.sub(r"[^A-Za-z0-9]+", " ", query_text).strip().lower()
    terms = [t for t in qtxt.split() if len(t) >= 4]

    # parsed query (looser)
    try:
        q_parsed = qp.parse(qtxt) if qtxt else None
    except Exception:
        q_parsed = None

    # stricter min-should-match OR (forces overlap with at least m terms)
    q_min = None
    if terms:
        m = max(2, min(4, int(len(terms) * 0.30)))  # 2..4, ~30% of terms
        field_terms = [Term(fn, t) for fn in fields for t in terms]
        q_min = Or(field_terms, minmatch=m)

    # combine: parsed OR minmatch; if both missing, match-all as a last resort
    if q_parsed and q_min:
        q = Or([q_parsed, q_min])
    elif q_parsed:
        q = q_parsed
    elif q_min:
        q = q_min
    else:
        q = Every(fields[-1])

    with ix.searcher(weighting=scoring.BM25F(k1=k1, B=b)) as s:
        hits = s.search(q, limit=k)
        return _ids_with_tail_trim(hits, keep_top_pct=keep_top_pct)


# -------------------------
# Question loaders (two formats)
# -------------------------
def load_questions(qpath):
    with open(qpath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Format A (mini_dev): { "question text": { "distribution": {...}, "supports": [] }, ... }
    if isinstance(data, dict) and data and all(isinstance(v, dict) and "distribution" in v for v in data.values()):
        items = []
        for q_text, obj in data.items():
            options = list(obj["distribution"].keys())
            items.append({"question": q_text, "options": options})
        return items

    # Format B: [ {"question": "...", "options": [...]}, ... ]
    if isinstance(data, list) and data and "question" in data[0] and "options" in data[0]:
        return data

    # Fallback: single-question dict?
    if isinstance(data, dict) and "question" in data and "options" in data:
        return [data]

    raise ValueError("Unrecognised questions file format.")


# -------------------------
# Dense artifacts + helpers
# -------------------------
def load_dense_artifacts(cfg):
    if cfg["mode"] != "full" or not cfg["index"]["dense"]["enabled"]:
        return None

    force_numpy = bool(cfg["index"]["dense"].get("force_numpy", False))  # <-- add

    ddir = cfg["index"]["dense"]["dir_full"]
    ids_path   = os.path.join(ddir, "ids.json")
    faiss_path = os.path.join(ddir, "faiss.index")
    vecs_path  = os.path.join(ddir, "vecs.npy")

    if not os.path.exists(ids_path):
        print("[Dense] Missing ids.json ... Falling back to BM25.")
        return None
    if (faiss is not None and not os.path.exists(faiss_path) and not os.path.exists(vecs_path)) \
       or (faiss is None and not os.path.exists(vecs_path)):
        print("[Dense] Missing dense index (faiss.index/vecs.npy). Falling back to BM25.")
        return None

    with open(ids_path, "r", encoding="utf-8") as f:
        dense_ids = json.load(f)

    # respect force_numpy flag
    if (not force_numpy) and faiss is not None and os.path.exists(faiss_path):
        idx = faiss.read_index(faiss_path)
        return {"faiss": idx, "ids": dense_ids, "vecs": None}

    vecs = np.load(vecs_path)
    return {"faiss": None, "ids": dense_ids, "vecs": vecs}



def load_doc_embeddings_map(cfg):
    if cfg["mode"] != "full":
        return None
    data = np.load(cfg["data"]["full"]["embeddings_npz"], allow_pickle=True)

    emb_map = {}
    if "ids" in data and "embeddings" in data:
        ids_arr = data["ids"]
        vecs = data["embeddings"].astype("float32")
        if cfg["index"]["dense"]["normalize"]:
            vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
        if getattr(ids_arr, "dtype", None) == object:
            ids_list = [str(x) for x in ids_arr.tolist()]
        else:
            ids_list = [str(x) for x in ids_arr]
        emb_map = dict(zip(ids_list, vecs))
    else:
        # dict fallback
        mapping = None
        if "id_to_embedding" in data:
            mapping = data["id_to_embedding"].item()
        else:
            for k in data.files:
                arr = data[k]
                if arr.shape == ():
                    mapping = arr.item()
                    break
        if not isinstance(mapping, dict):
            raise ValueError("[Dense] NPZ missing ('ids','embeddings') and no 'id_to_embedding' dict.")
        # normalize if requested
        for k, v in mapping.items():
            vec = np.asarray(v, dtype="float32")
            if cfg["index"]["dense"]["normalize"]:
                vec = vec / (np.linalg.norm(vec) + 1e-12)
            emb_map[str(k)] = vec

    return emb_map


def prf_vector_weighted(bm25_ids, emb_map, weights=None, topm=50):
    if not bm25_ids: return None
    m = min(topm, len(bm25_ids))
    vecs, ws = [], []
    for i, did in enumerate(bm25_ids[:m]):
        if did in emb_map:
            vecs.append(emb_map[did])
            ws.append(weights[i] if weights is not None else 1.0)
    if not vecs: return None
    v = (np.vstack(vecs) * np.array(ws)[:,None]).sum(axis=0).astype("float32")
    v /= (np.linalg.norm(v) + 1e-12)
    return v


def dense_search(vec, dense, topk, sim_min=0.15):
    if vec is None: return []
    if dense["faiss"] is not None:
        D, I = dense["faiss"].search(vec[None,:], topk)
        pairs = [(dense["ids"][int(i)], float(D[0, j])) for j, i in enumerate(I[0]) if int(i) >= 0]
    else:
        sims  = dense["vecs"].dot(vec)
        order = np.argsort(-sims)[:topk]
        pairs = [(dense["ids"][int(i)], float(sims[int(i)])) for i in order]

    # drop extremely low sims
    return [doc_id for doc_id, sim in pairs if sim >= sim_min]


def rrf_fuse(bm25_ids, dense_ids, rrf_k=60):
    """Reciprocal Rank Fusion (deterministic tie-break by doc_id)."""
    rankA = {d: i for i, d in enumerate(bm25_ids)}
    rankB = {d: i for i, d in enumerate(dense_ids)}
    docs = set(rankA) | set(rankB)
    scores = {}
    for d in docs:
        s = 0.0
        if d in rankA:
            s += 1.0 / (rrf_k + 1 + rankA[d])
        if d in rankB:
            s += 1.0 / (rrf_k + 1 + rankB[d])
        scores[d] = s
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]

def dedup_preserve_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# -------------------------
# Main run
# -------------------------
def run(cfg):
    
    # Open sparse index
    ix_dir = cfg["index"]["sparse"]["dir_mini"] if cfg["mode"] == "mini" else cfg["index"]["sparse"]["dir_full"]
    if not os.path.isdir(ix_dir):
        raise FileNotFoundError(f"[Sparse] Index directory not found: {ix_dir}. Did you run `python -m index.build`?")
    ix = index.open_dir(ix_dir)

    # Dense artifacts (only if enabled in full)
    dense = load_dense_artifacts(cfg)
    emb_map = load_doc_embeddings_map(cfg) if dense else None

    # Load questions (both formats)
    qpath = cfg["data"]["mini"]["questions_path"] if cfg["mode"] == "mini" else cfg["data"]["full"]["questions_path"]
    questions = load_questions(qpath)
    
    start = time.time()
    bm25_hits_list, entropy_list = [], []
    def _entropy(pdict):
        probs = list(pdict.values())
        return -sum(p*math.log2(p) for p in probs if p > 0)


    # Config knobs
    bm25_topk   = int(cfg["retrieve"]["bm25_topk"])
    dense_topk  = int(cfg["retrieve"]["dense_topk"])
    rrf_k       = int(cfg["retrieve"]["fusion"]["rrf_k"])
    target_k    = int(cfg["retrieve"]["supports"]["target_k"])
    ensure_ascii = bool(cfg.get("run", {}).get("ascii_only", True))

    keep_top_pct = int(cfg.get("retrieve", {}).get("bm25_keep_top_pct", 25))
    precise_min  = int(cfg.get("retrieve", {}).get("precise_min", 150))
    prf_topm     = int(cfg["retrieve"].get("prf_topm", 50))
    dense_sim_min = float(cfg["retrieve"].get("dense_sim_min", 0.15))
    

    out_rows = []
    for q in questions:
        query_text = q["question"]
        options = q["options"]

        # 1) BM25
        raw_text = query_text
        qnorm = normalize_query(raw_text)
        qnorm = maybe_expand_query(qnorm, options, cfg)
        bm25_ids = retrieve_ids(ix, qnorm, bm25_topk,
                                cfg["index"]["sparse"]["bm25"]["k1"],
                                cfg["index"]["sparse"]["bm25"]["b"],
                                keep_top_pct=keep_top_pct,
                                precise_min=precise_min
                                )
        print(f"[Debug] bm25_hits={len(bm25_ids)} dense_enabled={bool(dense)}")
        
        bm25_hits_list.append(len(bm25_ids))


        # 2) Dense + fusion + fallback when BM25 = 0
        dense_ids = []  
        if dense and emb_map:
            if bm25_ids:
                # normal path: PRF from BM25 hits
                weights = [1.0 / (i + 1) for i in range(len(bm25_ids))]
                vec = prf_vector_weighted(bm25_ids, emb_map, weights=weights, topm=min(50, len(bm25_ids))
                    )
                dense_ids = dense_search(vec, dense, dense_topk) if vec is not None else []
                fused = rrf_fuse(bm25_ids, dense_ids, rrf_k=rrf_k)
                ids = dedup_preserve_order(fused)
            else:
                seed_text = query_text + " " + " ".join(options)
                seed_ids = retrieve_ids(ix, seed_text, min(100, bm25_topk),
                        cfg["index"]["sparse"]["bm25"]["k1"],
                        cfg["index"]["sparse"]["bm25"]["b"])
                weights = [1.0 / (i + 1) for i in range(len(seed_ids))]
                vec = prf_vector_weighted(seed_ids, emb_map, weights=weights, topm=min(50, len(seed_ids))
                )
                if vec is not None:
                    dense_ids = dense_search(vec, dense, dense_topk)
                    ids = dedup_preserve_order(rrf_fuse(seed_ids, dense_ids, rrf_k=rrf_k))
                else:
                    ids = seed_ids
        else:
            ids = bm25_ids

        # 3) Supports: exactly target_k, unique-first then cycle
        ids = dedup_preserve_order(ids)
        supports = ids[:target_k]
        
        if len(supports) < target_k:
            # collect near-miss from the *rest* of BM25 then dense, skipping seen
            pool = []
            pool.extend([d for d in bm25_ids if d not in supports])
            if dense_ids:
                pool.extend([d for d in dense_ids if d not in supports])
            for d in pool:
                if len(supports) >= target_k: break
                supports.append(d)
        # guarantee uniqueness and size
        supports = dedup_preserve_order(supports)[:target_k]


        # 4) Distribution: switch by predict.method (uniform vs keyword_vote)
        docs_path = cfg["data"]["mini"]["documents_path"] if cfg["mode"]=="mini" else cfg["data"]["full"]["documents_path"]
        alpha       = float(cfg.get("predict", {}).get("smoothing_alpha", 0.5))
        temperature = float(cfg.get("predict", {}).get("temperature", 0.85))
        top_docs_for_vote = int(cfg.get("predict", {}).get("top_docs_for_vote", 12))
        method = (cfg.get("predict", {}) or {}).get("method", "keyword_vote")
        print(f"[Config] predict.method={method}")  # debug
        
        if method == "uniform":
            n = max(1, len(options))
            dist = {opt: 1.0 / n for opt in options}

        elif method == "hf_zero_shot":
            dist = zero_shot_distribution(options, supports, docs_path, top_docs=top_docs_for_vote)

        elif method == "blend_zs_keyword":
            # 1) keyword vote (sharp settings internally)
            kv = keyword_vote_distribution(query_text, options, supports, docs_path,
            top_docs=top_docs_for_vote, alpha=0.0, temperature=1.0, cfg=cfg)
            # 2) zero-shot
            zs = zero_shot_distribution(options, supports, docs_path, top_docs=top_docs_for_vote)
            beta = float(cfg.get("predict", {}).get("blend_beta", 0.6))  # 0.4–0.7 reasonable
            # Blend + renormalise
            dist = {opt: beta*zs.get(opt,0.0) + (1.0-beta)*kv.get(opt,0.0) for opt in options}
            Z = sum(dist.values()) or 1.0
            dist = {k: v/Z for k, v in dist.items()}

        else:  # "keyword_vote"
            dist = keyword_vote_distribution(
            query_text, options, supports, docs_path,
            top_docs=top_docs_for_vote, alpha=alpha, temperature=temperature, cfg=cfg)


        entropy_list.append(_entropy(dist))

        out_rows.append({"question": query_text,
                "distribution": json.dumps(dist, ensure_ascii=ensure_ascii),
                "supports": json.dumps(supports, ensure_ascii=ensure_ascii),
                })


    # 5) Write CSV
    out_csv = cfg["run"]["output_csv"]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "distribution", "supports"])
        writer.writeheader()
        writer.writerows(out_rows)
        
    metrics = {
    "bm25_hits_avg": sum(bm25_hits_list)/max(1,len(bm25_hits_list)),
    "entropy_avg":   sum(entropy_list)/max(1,len(entropy_list)),
    "runtime_sec":   round(time.time()-start, 3)
    }
    os.makedirs("reports/metrics", exist_ok=True)
    with open("reports/metrics/last_run.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("[Metrics]", metrics)

    print(f"[Run] Wrote {len(out_rows)} rows to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--api_key", type=str, default=None)
    # NEW: runtime retrieval toggles
    parser.add_argument("--disable-dense", action="store_true",
                    help="Ignore dense retrieval at run time")
    parser.add_argument("--force-numpy-dense", action="store_true",
                    help="Use NumPy dense backend even if FAISS exists")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    # env/flag overrides (no rebuild needed)
    dense_cfg = cfg.setdefault("index", {}).setdefault("dense", {})
    # via CLI flag OR env var RUN_DENSE=0/false
    run_dense_env = os.environ.get("RUN_DENSE", "").lower()
    if args.disable_dense or run_dense_env in {"0", "false", "no"}:
        dense_cfg["enabled"] = False

    # via CLI flag OR env var FORCE_NUMPY_DENSE=1/true
    force_numpy_env = os.environ.get("FORCE_NUMPY_DENSE", "").lower()
    if args.force_numpy_dense or force_numpy_env in {"1", "true", "yes"}:
        dense_cfg["force_numpy"] = True
    run(cfg)
