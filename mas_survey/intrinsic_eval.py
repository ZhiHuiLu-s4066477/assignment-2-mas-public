# intrinsic_eval.py
"""
Intrinsic evaluation tools for the MAS system.

What it checks
--------------
Ranker:
  - MRR@k, Recall@k, Hit rate
  - Pearson correlation of inverse rank vs found@k

Classifier:
  - Accuracy over probes

Usage
-----
python -m intrinsic_eval --config config.yaml

Inputs
------
- Whoosh index (mini/full)
- documents.jsonl
- Probe files:
    ranker_path -> {query, gold_doc_id}
    classifier_path -> {question, options, gold, [support_ids]}

Extras
------
- Dense retrieval (PRF + FAISS/NumPy) if enabled
- Reranking via Together API (requires TOGETHER_API_KEY)

Outputs
-------
- Prints metrics to console
- If run.intrinsic.out_dir is set:
    saves latest.json, timestamped JSON, and a short .txt summary
"""

import os, sys, json, math, argparse, yaml
from datetime import datetime
from whoosh import index

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mas_survey.run import (
    normalize_query, maybe_expand_query, retrieve_ids,
    zero_shot_distribution_router, keyword_vote_distribution,
    load_dense_artifacts, prf_vector_weighted, dense_search,
    rrf_fuse, dedup_preserve_order, build_supports, load_corpus_ids,
    apply_reranker,
)


# ------------------------------ IO helpers ------------------------------------
def load_jsonl(path):
    """Read a .jsonl file and yield one JSON object per line.

    Args: path (str): File path to the .jsonl file.

    Yields: dict: Parsed JSON data from each non-empty line.
    """

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ------------------------------ Metrics ---------------------------------------
def pearson_r(x, y):
    """Compute Pearson r; returns NaN for zero-variance or short vectors.

    Inputs:
        x (list[float]): First series.
        y (list[float]): Second series.

    Returns:
        float: Pearson correlation coefficient or NaN.
    """
    import statistics, math as _m
    if x is None or y is None or len(x) != len(y) or len(x) < 2:
        return float('nan')
    vx = statistics.pvariance(x)
    vy = statistics.pvariance(y)
    if vx == 0 or vy == 0:
        return float('nan')
    mx = statistics.mean(x); my = statistics.mean(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y)) / len(x)
    return cov / _m.sqrt(vx * vy)


# ------------------------------ Ranker: BM25-only -----------------------------
def ranker_intrinsic(cfg, ix, probes_path, limit=200, k_mrr=50, k_recalls=(10, 50), pearson_k=50, verbose=False):
    """Evaluate BM25 retrieval on probe queries.

    Metrics:
      - MRR@k_mrr
      - Recall@k for each value in k_recalls
      - Hit rate at `limit` (any correct doc in top-`limit`)
      - Average rank of gold documents
      - Pearson correlation between inverse rank and found@pearson_k

    Inputs:
      cfg (dict): Loaded YAML config.
      ix (whoosh.index.FileIndex): Open Whoosh index.
      probes_path (str): JSONL file with {"query", "gold_doc_id"}.
      limit (int): Top-k results to retrieve per query.
      k_mrr (int): k value for MRR@k.
      k_recalls (tuple[int, ...]): k values for Recall@k.
      pearson_k (int): k for the found@k indicator.
      verbose (bool): Print extra info if True.

    Returns:
       dict: Summary of evaluation metrics.
    """
    k1 = float(cfg["index"]["sparse"]["bm25"]["k1"])
    b  = float(cfg["index"]["sparse"]["bm25"]["b"])

    total = hits_any = 0
    sum_mrr = 0.0
    recalls = {k: 0 for k in k_recalls}
    ranks_found = []
    invrank, foundbin = [], []

    for ex in load_jsonl(probes_path):
        total += 1
        qtext = ex["query"]
        gold  = str(ex["gold_doc_id"])

        qnorm = normalize_query(qtext, ascii_only=False)
        ids = retrieve_ids(ix, qnorm, topk=int(limit), k1=k1, b=b, keep_top_pct=100, precise_min=1)

        try:
            r0 = ids.index(gold)  # 0-based
            r1 = r0 + 1
            hits_any += 1
            ranks_found.append(r1)

            if r1 <= k_mrr:
                sum_mrr += 1.0 / r1
            for k in k_recalls:
                if r1 <= k:
                    recalls[k] += 1

            invrank.append(1.0 / r1)
            foundbin.append(1 if r1 <= pearson_k else 0)
        except ValueError:
            invrank.append(0.0)
            foundbin.append(0)

    mrr_at_k = (sum_mrr / float(total)) if total else 0.0
    recall_at = {f"recall@{k}": (recalls[k] / float(total) if total else 0.0) for k in k_recalls}
    hit_rate = hits_any / float(total) if total else 0.0
    avg_rank_found = (sum(ranks_found) / float(len(ranks_found))) if ranks_found else None
    r = pearson_r(invrank, foundbin)

    return {
        f"mrr@{k_mrr}": mrr_at_k,
        **recall_at,
        f"hit_rate@{limit}": hit_rate,
        "avg_rank_found": avg_rank_found,
        f"pearson(invrank, found@{pearson_k})": r,
        "n": total,
    }


# ------------------------------ Ranker: post-rerank ---------------------------
def ranker_intrinsic_reranked(cfg, ix, probes_path, docs_path,
                              bm25_k=None, dense_k=None, cand_k=None,
                              k_mrr=50, k_recalls=(10, 50), pearson_k=50,
                              target_support_k=None):
    """Evaluate retrieval after fusion and optional reranking.

    Steps:
       1) BM25 retrieval
       2) Optional dense search (PRF centroid)
       3) RRF fusion + candidate truncation (cand_k)
       4) Optional Together rerank (if enabled)
       5) Optional fixed-size supports (target_support_k)
       6) Compute metrics on final list

    Metrics:
     - MRR@k_mrr
     - Recall@k for each value in k_recalls
     - Hit rate at len(eval_list): shown as "hit_rate@<target_support_k or cand_k>"
     - Average rank of correct docs
     - Pearson correlation between inverse rank and found@pearson_k

    Inputs:
      cfg (dict): Loaded YAML config.
      ix (whoosh.index.FileIndex): Open Whoosh index.
      probes_path (str): JSONL file with {"query", "gold_doc_id"}.
      docs_path (str): Path to documents.jsonl (for reranking).
      bm25_k (int | None): BM25 top-k, defaults to config.
      dense_k (int | None): Dense top-k, defaults to config.
      cand_k (int | None): Fused candidate cutoff.
      k_mrr (int): k value for MRR@k.
      k_recalls (tuple[int, ...]): k values for Recall@k.
      pearson_k (int): k for found@k indicator.
      target_support_k (int | None): Evaluate on a padded list of this size.

    Returns:
      dict: Summary of metrics.
    """

    
    rcfg = (cfg.get("retrieve", {}) or {})
    bm25_k = int(bm25_k or rcfg.get("bm25_topk", 200))
    dense_k = int(dense_k or rcfg.get("dense_topk", 400))
    cand_k  = int(cand_k  or ((cfg.get("run", {}).get("intrinsic", {}) or {}).get("candidate_k", 200)))
    target_support_k = int(target_support_k or ((cfg.get("run", {}).get("intrinsic", {}) or {}).get("target_support_k", 0)))

    use_dense     = bool((cfg.get("index", {}) or {}).get("dense", {}).get("enabled", False))
    rrf_k         = int(((rcfg.get("fusion", {}) or {}).get("rrf_k", 30)))
    dense_sim_min = float(rcfg.get("dense_sim_min", 0.15))
    prf_topm      = int(rcfg.get("prf_topm", 50))

    k1 = float(cfg["index"]["sparse"]["bm25"]["k1"])
    b  = float(cfg["index"]["sparse"]["bm25"]["b"])

    # Prepare dense/backend & corpus filter ONCE
    dense = load_dense_artifacts(cfg) if use_dense else None
    emb_keys = set(dense["emb_map"].keys()) if dense is not None else set()
    corpus_ids = load_corpus_ids(docs_path)

    total = hits_any = 0
    sum_mrr = 0.0
    recalls = {k: 0 for k in k_recalls}
    ranks_found = []
    invrank, foundbin = [], []

    for ex in load_jsonl(probes_path):
        total += 1
        qtext = ex["query"]
        gold  = str(ex["gold_doc_id"])
        qnorm = normalize_query(qtext, ascii_only=False)

        # BM25
        bm25_ids = retrieve_ids(ix, qnorm, topk=bm25_k, k1=k1, b=b, keep_top_pct=100, precise_min=1)
        bm25_ids = [d for d in bm25_ids if (not corpus_ids) or (str(d) in corpus_ids)]

        # --- PRF coverage (debug)
        if dense is not None:
            bm25_cov = sum(1 for d in bm25_ids if str(d) in emb_keys)
            print(f"[DBG] PRF seed coverage: {bm25_cov}/{len(bm25_ids)}")

        # Dense via PRF centroid (optional)
        if dense is not None:
            prf_vec   = prf_vector_weighted(bm25_ids, dense["emb_map"], topm=prf_topm)
            dense_ids = dense_search(prf_vec, dense, topk=dense_k, dense_sim_min=dense_sim_min) if prf_vec is not None else []
            dense_ids = [d for d in dense_ids if (not corpus_ids) or (str(d) in corpus_ids)]
        else:
            dense_ids = []

        # RRF fuse -> candidates
        fused = rrf_fuse(bm25_ids, dense_ids, rrf_k=rrf_k)
        candidates = dedup_preserve_order(fused)
        if cand_k > 0:
            candidates = candidates[:cand_k]

        # candidates (debug)
        print(f"[DBG] bm25={len(bm25_ids)} dense={len(dense_ids)} cand={len(candidates)}")

        # Rerank (if enabled)
        rer_cfg = (rcfg.get("rerank", {}) or {})
        if rer_cfg.get("enabled", False) and candidates:
            ranked = apply_reranker(qnorm, candidates, cfg, docs_path)
            ranked = [d for d in ranked if (not corpus_ids) or (str(d) in corpus_ids)]
            if not ranked:
                ranked = candidates
        else:
            ranked = candidates

        # Optional fixed-size supports
        eval_list = ranked
        if target_support_k and target_support_k > 0:
            eval_list = build_supports(
                primary_ids=ranked,
                target_k=target_support_k,
                pad_sources=[bm25_ids, dense_ids],
                corpus_ids=corpus_ids
            )

        # Metrics
        try:
            r0 = eval_list.index(gold)
            r1 = r0 + 1
            hits_any += 1
            ranks_found.append(r1)
            if r1 <= k_mrr:
                sum_mrr += 1.0 / r1
            for k in k_recalls:
                if r1 <= k:
                    recalls[k] += 1
            invrank.append(1.0 / r1)
            foundbin.append(1 if r1 <= pearson_k else 0)
        except ValueError:
            invrank.append(0.0)
            foundbin.append(0)

    mrr_at_k = (sum_mrr / float(total)) if total else 0.0
    recall_at = {f"recall@{k}": (recalls[k] / float(total) if total else 0.0) for k in k_recalls}
    hit_at_label = f"hit_rate@{target_support_k or cand_k}"
    hit_rate = hits_any / float(total) if total else 0.0
    avg_rank_found = (sum(ranks_found) / float(len(ranks_found))) if ranks_found else None
    r = pearson_r(invrank, foundbin)

    return {
        f"mrr@{k_mrr}": mrr_at_k,
        **recall_at,
        hit_at_label: hit_rate,
        "avg_rank_found": avg_rank_found,
        f"pearson(invrank, found@{pearson_k})": r,
        "n": total,
    }


# ------------------------------ Classifier ------------------------------------
def classifier_intrinsic(cfg, ix, probes_path, docs_path):
    """Evaluate the classifier (keyword_vote, together_zero_shot, or blend).

    Probe format: JSONL with {"question", "options", "gold", ["support_ids"]}

    Process:
      - Optionally expand supports using BM25
      - Generate option probabilities with the selected method
      - Choose the top option (argmax) and compute overall accuracy

    Inputs:
       cfg (dict): Loaded YAML config.
       ix (whoosh.index.FileIndex): Open Whoosh index.
       probes_path (str): Path to classifier probes JSONL.
       docs_path (str): Path to documents.jsonl.

    Returns: dict: {"accuracy": float, "n": int}
    """

    pcfg = (cfg.get("predict", {}) or {})
    alpha       = float(pcfg.get("smoothing_alpha", 0.0))
    temperature = float(pcfg.get("temperature", 0.85))
    top_docs    = int(pcfg.get("top_docs_for_vote", 12))
    method      = str(pcfg.get("method", "keyword_vote"))

    # Optional intrinsic knobs
    run_icfg = ((cfg.get("run", {}) or {}).get("intrinsic", {}) or {})
    use_probe_supports = bool(run_icfg.get("use_probe_supports", True))
    bm25_support_k     = int(run_icfg.get("bm25_support_k", 50))

    # BM25 params once
    k1 = float(cfg["index"]["sparse"]["bm25"]["k1"])
    b  = float(cfg["index"]["sparse"]["bm25"]["b"])

    correct, total = 0, 0
    for ex in load_jsonl(probes_path):
        qtext   = ex["question"]
        options = ex["options"]
        gold    = ex["gold"]
        supports= list(ex.get("support_ids") or [])

        # Build or top-up supports as needed
        if (not use_probe_supports) or (not supports) or (len(supports) < bm25_support_k):
            qnorm = normalize_query(qtext, ascii_only=False)
            qnorm = maybe_expand_query(qnorm, options, cfg)
            bm25_ids = retrieve_ids(ix, qnorm, topk=bm25_support_k, k1=k1, b=b, keep_top_pct=100, precise_min=1)
            if not supports:
                supports = bm25_ids
            elif len(supports) < bm25_support_k:
                seen = set(map(str, supports))
                for did in bm25_ids:
                    s = str(did)
                    if s not in seen:
                        supports.append(s)
                        seen.add(s)
                    if len(supports) >= bm25_support_k:
                        break

        # Score
        if method == "uniform":
            n = max(1, len(options))
            dist = {opt: 1.0 / n for opt in options}

        elif method in {"hf_zero_shot", "together_zero_shot", "blend_zs_keyword"}:
            zs = zero_shot_distribution_router(options, supports, docs_path, top_docs, cfg) or {}
            zs_sum = float(sum(zs.values()))
            if zs_sum <= 1e-12:
                # sensible fallback before blending
                kv_fb = keyword_vote_distribution(qtext, options, supports, docs_path,
                                                  top_docs=top_docs, alpha=alpha, temperature=temperature, cfg=cfg)
                zs = kv_fb
                zs_sum = float(sum(zs.values()))
            if zs_sum > 0:
                zs = {o: float(zs.get(o, 0.0)) / zs_sum for o in options}
            else:
                n = max(1, len(options))
                zs = {o: 1.0 / n for o in options}

            if method == "blend_zs_keyword":
                kv = keyword_vote_distribution(qtext, options, supports, docs_path,
                                               top_docs=top_docs, alpha=alpha, temperature=temperature, cfg=cfg)
                beta = float(pcfg.get("blend_beta", 0.7))
                beta = max(0.0, min(1.0, beta))
                dist = {o: beta * zs.get(o, 0.0) + (1.0 - beta) * kv.get(o, 0.0) for o in options}
                Z = sum(dist.values()) or 1.0
                dist = {k: v / Z for k, v in dist.items()}
            else:
                dist = zs

        else:
            dist = keyword_vote_distribution(qtext, options, supports, docs_path,
                                             top_docs=top_docs, alpha=alpha, temperature=temperature, cfg=cfg)

        pred = max(dist.items(), key=lambda kv: kv[1])[0]
        correct += int(pred == gold)
        total   += 1

    acc = correct / max(1, total)
    return {"accuracy": acc, "n": total}


# ------------------------------ Save results ----------------------------------
def _save_intrinsic(out_dir: str, payload: dict):
    """Save intrinsic results to JSON (latest + timestamped) and a short TXT summary.

    Inputs:
        out_dir (str): Output directory.
        payload (dict): Results object.
    """
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path   = os.path.join(out_dir, f"results_{ts}.json")
    latest_json = os.path.join(out_dir, "latest.json")
    txt_path    = os.path.join(out_dir, f"results_{ts}.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(latest_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # human-readable summary
    lines = []
    res = payload.get("results", {})
    if "ranker_bm25" in res:
        r = res["ranker_bm25"]
        lines.append(
            f"Ranker BM25: MRR@50={r.get('mrr@50', float('nan')):0.3f}  "
            f"Recall@10={r.get('recall@10', float('nan')):0.3f}  "
            f"Recall@50={r.get('recall@50', float('nan')):0.3f}  "
            f"Hit@200={r.get('hit_rate@200', float('nan')):0.3f}  "
            f"Pearson={r.get('pearson(invrank, found@50)', float('nan')):0.3f}  "
            f"(n={r.get('n')})"
        )
    if "ranker_reranked" in res:
        r = res["ranker_reranked"]
        # Note: hit@<cand_k> label depends on cand_k; we just print what's present.
        hit_keys = [k for k in r.keys() if k.startswith("hit_rate@")]
        hit_key = hit_keys[0] if hit_keys else "hit_rate@cand"
        lines.append(
            f"Ranker Reranked: MRR@50={r.get('mrr@50', float('nan')):0.3f}  "
            f"Recall@10={r.get('recall@10', float('nan')):0.3f}  "
            f"Recall@50={r.get('recall@50', float('nan')):0.3f}  "
            f"{hit_key}={r.get(hit_key, float('nan')):0.3f}  "
            f"Pearson={r.get('pearson(invrank, found@50)', float('nan')):0.3f}  "
            f"(n={r.get('n')})"
        )
    if "classifier" in res:
        c = res["classifier"]
        lines.append(f"Classifier: Acc={c.get('accuracy', float('nan')):0.3f}  (n={c.get('n')})")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------ Main ------------------------------------------
def main():
    """CLI entry point for intrinsic evaluation.

    Reads config, runs ranker/classifier evaluations if paths are provided,
    prints summaries, and writes outputs if configured.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--api_key", type=str, default=None, help="Together API key (optional)")
    args = p.parse_args()
    
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    mode      = cfg.get("mode", "mini")
    docs_path = (cfg.get("data", {}).get(mode, {}) or {}).get("documents_path")
    ix_dir    = (cfg["index"]["sparse"]["dir_mini"] if mode == "mini" else cfg["index"]["sparse"]["dir_full"])
    ix        = index.open_dir(ix_dir)

    probes = (cfg.get("data", {}).get("probes", {}) or {})
    ranker_path     = probes.get("ranker_path")
    classifier_path = probes.get("classifier_path")

    results = {}

    # Ranker: BM25-only (pre-rerank)
    if ranker_path:
        r_bm25 = ranker_intrinsic(cfg, ix, ranker_path)
        results["ranker_bm25"] = r_bm25
        print(
        "[Intrinsic][Ranker BM25] "
        f"MRR@50={r_bm25['mrr@50']:.3f} | "
        f"R@10={r_bm25['recall@10']:.3f} | "
        f"R@50={r_bm25['recall@50']:.3f} | "
        f"Hit@200={r_bm25['hit_rate@200']:.3f} | "
        f"Pearson={r_bm25.get('pearson(invrank, found@50)', float('nan')):.3f} "
        f"(n={r_bm25['n']})"
        )

        rcfg = (cfg.get("retrieve", {}) or {}).get("rerank", {}) or {}
        eval_rr = bool(((cfg.get("run", {}) or {}).get("intrinsic", {}) or {}).get("eval_reranker", True))
        cand_k  = int(((cfg.get("run", {}) or {}).get("intrinsic", {}) or {}).get("candidate_k", 200))
        target_support_k = int(((cfg.get("run", {}) or {}).get("intrinsic", {}) or {}).get("target_support_k", 0))

        if eval_rr:
            r_rr = ranker_intrinsic_reranked(
            cfg, ix, ranker_path, docs_path,
            cand_k=cand_k,
            target_support_k=target_support_k
            )
            results["ranker_reranked"] = r_rr
            hit_key = [k for k in r_rr if k.startswith("hit_rate@")][0]
            print(
            "[Intrinsic][Ranker Reranked] "
            f"MRR@50={r_rr['mrr@50']:.3f} | "
            f"R@10={r_rr['recall@10']:.3f} | "
            f"R@50={r_rr['recall@50']:.3f} | "
            f"{hit_key}={r_rr[hit_key]:.3f} | "
            f"Pearson={r_rr.get('pearson(invrank, found@50)', float('nan')):.3f} "
            f"(n={r_rr['n']})"
            )


    # Classifier
    if classifier_path:
        c = classifier_intrinsic(cfg, ix, classifier_path, docs_path)
        results["classifier"] = c
        print(f"[Intrinsic][Classifier] Acc={c['accuracy']:.3f} (n={c['n']})")

    # Write to disk if configured
    out_dir = ((cfg.get("run", {}) or {}).get("intrinsic", {}) or {}).get("out_dir")
    if out_dir:
        payload = {
            "config_path": os.path.abspath(args.config),
            "mode": mode,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "results": results,
        }
        out_dir_abs = out_dir if os.path.isabs(out_dir) else os.path.abspath(os.path.join(REPO_ROOT, out_dir))
        _save_intrinsic(out_dir_abs, payload)
        print(f"[Intrinsic] Saved results to {out_dir_abs}/ (latest.json + timestamped files)")


if __name__ == "__main__":
    main()
