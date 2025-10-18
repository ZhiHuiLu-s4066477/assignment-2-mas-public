# probes/make_probes.py
"""
Generate intrinsic probe sets for the MAS system.

What it does
------------
Creates small probe files for testing retrieval and classification.

- Uses config.yaml to find data, index, and output paths
- Samples N probes from the dev set (seeded for reproducibility)
- For each probe:
    * Ranker: {"query", "gold_doc_id"} — first retrieved doc is gold
    * Classifier: {"question", "options", "gold", "support_ids": [...]}

Usage
-----
python -m probes.make_probes --config config.yaml

Inputs
------
- Questions: data/dev/dev.json (or mini)
- Ground truth: data/dev/dev_groundtruth.json
- Whoosh index: built via index/build.py

Outputs
-------
- data/probes/ranker_15.jsonl
- data/probes/classifier_15.jsonl

Each line is one example for intrinsic evaluation.
"""

import os, sys, json, yaml, random, argparse
from typing import Dict, List, Tuple
from whoosh import index
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# import helpers from pipeline
from mas_survey.run import normalize_query, maybe_expand_query, retrieve_ids 


def _load_json(path: str):
    """Load a JSON file and return its contents."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_cfg_paths(cfg: Dict, key: str, mode: str) -> str:
    """Return the correct data path for mini/full mode."""
    if mode == "mini":
        return cfg["data"]["mini"][key]
    return cfg["data"]["full"][key]


def _pick_support_ids(
    ix, query_norm: str, cfg: Dict, topk_search: int, k1: float, b: float, supports_k: int
) -> List[str]:
    """Retrieve BM25 results and return the top-K unique doc IDs.

    Inputs:
        ix: Whoosh index.
        query_norm (str): Normalised question text.
        cfg (dict): Full YAML config.
        topk_search (int): Max number of hits to retrieve.
        k1, b (float): BM25 parameters.
        supports_k (int): Number of support IDs to keep.

    Returns:
        list[str]: Top-K unique document IDs.
    """
    ids = retrieve_ids(
        ix,
        query_norm,
        topk=topk_search,
        k1=k1,
        b=b,
        keep_top_pct=int(cfg.get("retrieve", {}).get("bm25_keep_top_pct", 100)),
        precise_min=int(cfg.get("retrieve", {}).get("precise_min", 20)),
    ) or []

    # Keep order, deduplicate, cast to str
    seen = set()
    support_ids: List[str] = []
    for did in ids:
        s = str(did)
        if s in seen:
            continue
        seen.add(s)
        support_ids.append(s)
        if len(support_ids) >= supports_k:
            break
    return support_ids


def _collect_items(qs: Dict, gold: Dict) -> List[Tuple[str, List[str], str]]:
    """Convert question/gold dicts into [(question, options, gold_option), ...]."""
    items: List[Tuple[str, List[str], str]] = []
    for qtext, obj in qs.items():
        # gold distribution for this question
        gdist = (gold.get(qtext) or {}).get("distribution") or {}
        if not gdist:
            continue
        options = list((obj.get("distribution") or {}).keys())
        if not options:
            continue
        gold_opt = max(gdist.items(), key=lambda kv: kv[1])[0]
        items.append((qtext, options, gold_opt))
    return items


def main(config_path: str = "config.yaml"):
    """Main probe generation routine.

    Steps:
      1. Load config, dev questions, and ground truth.
      2. Randomly sample N question–option pairs.
      3. Retrieve supports via BM25.
      4. Save both ranker and classifier probe files.
    """
    cfg = yaml.safe_load(open(config_path, "r", encoding="utf-8"))

    mode = cfg.get("mode", "mini")  # "mini" | "full"
    pg = cfg.get("probes_gen", {})  # optional block

    # Inputs
    qpath = _resolve_cfg_paths(cfg, "questions_path", mode)
    gpath = pg.get("dev_groundtruth_path") or "./data/dev/dev_groundtruth.json"

    # Outputs
    out_ranker = pg.get("out_ranker") or "data/probes/ranker_15.jsonl"
    out_classifier = pg.get("out_classifier") or "data/probes/classifier_15.jsonl"

    # Get parameters
    N = int(pg.get("n", 15))
    seed = int(pg.get("seed", 42))
    supports_k = int(pg.get("supports_k", 5))  # <— NEW: how many support doc IDs per probe
    topk_search = int(cfg.get("retrieve", {}).get("bm25_topk", 200))

    # Index location & BM25 params
    ix_dir = (cfg["index"]["sparse"]["dir_mini"] if mode == "mini" else cfg["index"]["sparse"]["dir_full"])
    k1 = float(cfg["index"]["sparse"]["bm25"]["k1"])
    b = float(cfg["index"]["sparse"]["bm25"]["b"])

    # ---- Load data
    qs = _load_json(qpath)          # {"Question text": {"distribution": {...}}}
    gold = _load_json(gpath)        # {"Question text": {"distribution": {...}}}

    items = _collect_items(qs, gold)
    if not items:
        raise RuntimeError("No (question, options, gold) items could be constructed from inputs.")

    random.seed(seed)
    random.shuffle(items)
    items = items[:N]

    # ---- Open index
    if not os.path.isdir(ix_dir):
        raise FileNotFoundError(f"Whoosh index directory not found: {ix_dir}")
    ix = index.open_dir(ix_dir)

    # ---- Prepare outputs
    os.makedirs(os.path.dirname(out_ranker), exist_ok=True)
    os.makedirs(os.path.dirname(out_classifier), exist_ok=True)

    with open(out_ranker, "w", encoding="utf-8") as ranker_f, open(out_classifier, "w", encoding="utf-8") as clf_f:
        for qtext, options, gold_opt in items:
            # Retrieval query: question + gold option (bias toward evidence for gold)
            qnorm = normalize_query(f"{qtext} {gold_opt}", ascii_only=False)
            qnorm = maybe_expand_query(qnorm, options=None, cfg=cfg)

            support_ids = _pick_support_ids(ix, qnorm, cfg, topk_search, k1, b, supports_k)

            if not support_ids:
                # If retrieval fails, skip this probe to avoid writing a degenerate item
                continue

            # Ranker probe uses the first support as the "gold" doc
            ranker_f.write(json.dumps({"query": qtext, "gold_doc_id": support_ids[0]}) + "\n")

            # Classifier probe includes all supports
            clf_f.write(json.dumps(
                {
                    "question": qtext,
                    "options": options,
                    "gold": gold_opt,
                    "support_ids": support_ids,
                }
            ) + "\n")

    print(f"Wrote {out_ranker} and {out_classifier} "
          f"(N={len(items)}, supports_k={supports_k}, seed={seed}, mode={mode})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    main(args.config)
