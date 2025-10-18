# index/build.py
"""
Build MAS indexes: sparse (Whoosh) and optional dense (FAISS/NumPy).

What it does
------------
- Builds a Whoosh index over selected text fields with a configurable analyzer
  (lowercase, accent fold, stopwords, optional stemming).
- Optionally builds a dense index from `id_to_embedding.npz`:
  writes `ids.json`, `meta.json`, and either `faiss.index` (if FAISS is available)
  or `vecs.npy`.

Config
----------------
mode: mini | full
index.sparse: dirs/fields/analyzer settings
index.dense: {enabled, dir_full, normalize}
data.mini/full: {documents_path, [embeddings_npz]}

CLI
---
python -m index.build --config config.yaml
# also accepts a positional config path

Notes
-----
- Target output dirs are cleared before writing (avoids Whoosh collisions).
- Dense index builds only in mode="full" and when index.dense.enabled = true.
"""

import os, json, yaml, argparse, shutil
import numpy as np
from whoosh import index, fields
from whoosh.analysis import RegexTokenizer, LowercaseFilter, StopFilter, CharsetFilter, StemFilter
from whoosh.analysis import STOP_WORDS  
from whoosh.support.charset import accent_map
try:
    import faiss 
except Exception:
    faiss = None


def make_analyzer(cfg):
    """Create a Whoosh analyzer pipeline from config settings.

    Steps (optional, applied in order):
       1. Lowercasing
       2. Accent folding
       3. Stopword removal (keeps "no", "not", "none", "nor")
       4. Stemming

    Inputs:
       cfg (dict): Loaded YAML config.

    Returns:
       whoosh.analysis.Analyzer: The configured analyzer.
    """
    
    pre = (cfg.get("index", {}).get("sparse", {}).get("preprocess", {})) or {}
    a = RegexTokenizer()
    if pre.get("lowercase", True):
        a |= LowercaseFilter()
    if pre.get("fold_accents", True):
        a |= CharsetFilter(accent_map)
    if pre.get("stopwords", True):
        # Use current Whoosh stop list and keep common negations
        custom = set(STOP_WORDS) - {"no", "not", "none", "nor"}
        a |= StopFilter(stoplist=frozenset(custom), minsize=2)
    if pre.get("stem", False):
        a |= StemFilter()
    return a


def _ensure_empty_dir(path: str):
    """Delete and recreate a directory to avoid whoosh.create_in collisions.

    Input:
        path (str): Directory path to reset.
    """
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)

def build_sparse_index(cfg):
    """Build a Whoosh sparse index over selected fields.

    Reads `documents.jsonl` and indexes the `"id"` plus chosen text fields.
    Analyzer and writer settings are taken from the config.

    Inputs:
       cfg (dict): Loaded YAML config with index and data settings.

    Raises: FileNotFoundError if the documents file is missing.
    """

    out_dir = cfg["index"]["sparse"]["dir_mini"] if cfg["mode"] == "mini" else cfg["index"]["sparse"]["dir_full"]
    _ensure_empty_dir(out_dir)

    #---- config knobs ----
    fields_to_index = cfg["index"]["sparse"].get("fields", ["title","description","post_content","content"])
    phrase = bool(cfg["index"]["sparse"].get("phrase", False))
    wcfg = cfg["index"]["sparse"].get("writer", {})
    limitmb  = int(wcfg.get("limitmb", 1024))
    procs    = int(wcfg.get("procs", 0))          
    multiseg = bool(wcfg.get("multisegment", True))

    # --- schema with analyzer ---
    analyzer = make_analyzer(cfg)
    schema_fields = {"id": fields.ID(stored=True, unique=True)}
    for name in fields_to_index:
        schema_fields[name] = fields.TEXT(stored=False, analyzer=analyzer, phrase=phrase)
    schema = fields.Schema(**schema_fields)

    ix = index.create_in(out_dir, schema)
    writer = ix.writer(limitmb=limitmb, procs=procs, multisegment=multiseg)

    docs_path = cfg["data"]["mini"]["documents_path"] if cfg["mode"] == "mini" else cfg["data"]["full"]["documents_path"]
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"[Sparse] documents file not found: {docs_path}")

    count = 0
    with open(docs_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            doc = {"id": str(d["id"])}
            for name in fields_to_index:
                doc[name] = d.get(name, "")
            writer.add_document(**doc)
            count += 1
            if count % 10000 == 0:
                print(f"[Sparse] indexed {count} docs...")

    writer.commit()
    print(f"[Sparse] Built Whoosh index at {out_dir} (docs={count}, fields={fields_to_index}, phrase={phrase}, limitmb={limitmb}, multiseg={multiseg})")


def build_dense_index(cfg):
    """Build a dense index (FAISS or NumPy) from `id_to_embedding.npz`.

    Runs only in `mode="full"` when `index.dense.enabled` is true.

    Supports two NPZ formats:
       - {'ids': (N,), 'embeddings': (N, D)}
       - {'id_to_embedding': {id: vector}}

    Optionally applies L2 normalization (for cosine via inner product).
    Writes:
      - ids.json
      - meta.json: {engine, normalized, dim, count}
      - faiss.index (if FAISS available) or vecs.npy (NumPy fallback)

    Inputs:
      cfg (dict): Loaded YAML config with dense index settings.

    Raises:
       FileNotFoundError: If the embeddings file is missing.
       ValueError: If the NPZ format or counts are invalid.
    """

    if cfg["mode"] != "full" or not cfg["index"]["dense"]["enabled"]:
        print("[Dense] Skipped (mini mode or disabled).")
        return

    out_dir = cfg["index"]["dense"]["dir_full"]
    _ensure_empty_dir(out_dir)

    npz_path = cfg["data"]["full"]["embeddings_npz"]
    if not npz_path or not os.path.exists(npz_path):
        raise FileNotFoundError(f"[Dense] embeddings NPZ not found: {npz_path}")

    # allow_pickle=True to handle object arrays / dict NPZ
    data = np.load(npz_path, allow_pickle=True)

    # Support both formats:
    # A) keys: "ids" (N,) and "embeddings" (N,D)
    # B) key:  "id_to_embedding" -> dict(id -> vector)
    if "ids" in data and "embeddings" in data:
        ids_arr = data["ids"]
        vecs = data["embeddings"].astype("float32")
        # ids may be object dtype; convert safely to list[str]
        if getattr(ids_arr, "dtype", None) == object:
            ids = [str(x) for x in ids_arr.tolist()]
        else:
            ids = [str(x) for x in ids_arr]
    else:
        # try dict fallback
        possible_keys = [k for k in data.files if isinstance(data[k], np.ndarray)]
        mapping = None
        if "id_to_embedding" in data:
            mapping = data["id_to_embedding"].item()
        elif possible_keys:
            # sometimes a single 0-d object array holds the dict
            arr = data[possible_keys[0]]
            mapping = arr.item() if arr.shape == () else None
        if not isinstance(mapping, dict):
            raise ValueError("[Dense] NPZ does not contain ('ids','embeddings') or a dict('id_to_embedding').")
        # build arrays from dict
        ids = [str(k) for k in mapping.keys()]
        vecs = np.vstack([np.asarray(v, dtype="float32") for v in mapping.values()])

    if len(ids) != vecs.shape[0]:
        raise ValueError(f"[Dense] ids({len(ids)}) != embeddings({vecs.shape[0]})")

    if cfg["index"]["dense"]["normalize"]:
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)

    with open(os.path.join(out_dir, "ids.json"), "w", encoding="utf-8") as f:
        json.dump(ids, f)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"engine": "faiss" if faiss else "numpy",
                   "normalized": bool(cfg["index"]["dense"]["normalize"]),
                   "dim": int(vecs.shape[1]),
                   "count": int(vecs.shape[0])}, f)

    if faiss is None:
        np.save(os.path.join(out_dir, "vecs.npy"), vecs)
        print(f"[Dense] FAISS not installed; saved NumPy vectors at {out_dir}")
    else:
        idx = faiss.IndexFlatIP(vecs.shape[1])  # cosine if normalised
        idx.add(vecs)
        faiss.write_index(idx, os.path.join(out_dir, "faiss.index"))
        print(f"[Dense] Built FAISS index with {len(ids)} vectors → {out_dir}")


def main():
    """CLI entry point.

    Parses args, loads config, builds the sparse index (always),
    then the dense index (only if enabled and mode='full').
    """
    p = argparse.ArgumentParser(
        description="Build sparse/dense indexes from documents.jsonl / id_to_embedding.npz"
    )
    # Support both styles: positional and/or --config
    p.add_argument("config", nargs="?", default=None, help="Path to config.yaml (positional)")
    p.add_argument("--config", dest="config_opt", type=str, default=None, help="Path to config.yaml (flag)")
    p.add_argument("--api_key", type=str, default=None, help="API key (unused)")
    args = p.parse_args()

    config_path = args.config_opt or args.config or "config.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    build_sparse_index(cfg)
    build_dense_index(cfg)


if __name__ == "__main__":
    main()

