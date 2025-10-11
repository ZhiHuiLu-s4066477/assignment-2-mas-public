#!/usr/bin/env python3
import json, csv, math, argparse
from pathlib import Path

def load_doc_ids(documents_jsonl):
    ids = set()
    with open(documents_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                ids.add(str(d.get("id")))
            except Exception as e:
                raise RuntimeError(f"Failed to parse JSONL line: {e}")
    return ids

def approx_equal(a, b, tol=1e-6):
    return abs(a - b) <= tol

def validate_row(row, doc_ids, tol=1e-6, require_unique_supports=True):
    errors = []

    # Check columns
    for col in ("question", "distribution", "supports"):
        if col not in row:
            errors.append(f"missing column '{col}'")
            return errors

    # Distribution
    try:
        dist = json.loads(row["distribution"])
        if not isinstance(dist, dict) or not dist:
            errors.append("distribution must be a non-empty JSON object")
            return errors
        total = 0.0
        for k, v in dist.items():
            try:
                val = float(v)
            except Exception:
                errors.append(f"distribution value for '{k}' is not numeric: {v!r}")
                continue
            if val < 0.0 or not math.isfinite(val):
                errors.append(f"distribution value for '{k}' must be non-negative and finite: {v!r}")
            total += val
        if not approx_equal(total, 1.0, tol):
            errors.append(f"distribution probabilities must sum to 1 (±{tol}); got {total:.12f}")
    except Exception as e:
        errors.append(f"distribution is not valid JSON: {e}")
        return errors

    # Supports
    try:
        supports = json.loads(row["supports"])
        if not isinstance(supports, list):
            errors.append("supports must be a JSON array")
            return errors
        if len(supports) != 100:
            errors.append(f"supports must contain exactly 100 ids; got {len(supports)}")
        if require_unique_supports and len(set(map(str, supports))) != 100:
            errors.append("supports must be 100 unique ids (duplicates found)")
        missing = [s for s in supports if str(s) not in doc_ids]
        if missing:
            errors.append(f"{len(missing)} support ids not found in documents.jsonl (e.g., {missing[:3]})")
    except Exception as e:
        errors.append(f"supports is not valid JSON: {e}")
        return errors

    return errors

def main():
    ap = argparse.ArgumentParser(description="Validate MAS Task 1 submission CSV.")
    ap.add_argument("csv_path", help="Path to submission CSV")
    ap.add_argument("documents_jsonl", help="Path to documents.jsonl (mini or full)")
    ap.add_argument("--tolerance", type=float, default=1e-6,
                    help="Sum-to-one tolerance for distribution (default 1e-6)")
    ap.add_argument("--expect_rows", type=int, default=None,
                    help="If set, assert this exact number of rows in CSV")
    ap.add_argument("--allow_duplicate_supports", action="store_true",
                    help="Allow duplicates in supports (not recommended)")
    args = ap.parse_args()

    doc_ids = load_doc_ids(args.documents_jsonl)

    rows = []
    with open(args.csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    if args.expect_rows is not None and len(rows) != args.expect_rows:
        print(f"[FAIL] Expected {args.expect_rows} rows, found {len(rows)}")
        raise SystemExit(2)

    total_errors = 0
    for i, row in enumerate(rows):
        errs = validate_row(
            row, doc_ids, tol=args.tolerance,
            require_unique_supports=not args.allow_duplicate_supports
        )
        if errs:
            total_errors += len(errs)
            print(f"[Row {i}] FAIL:")
            for e in errs:
                print("  -", e)

    if total_errors == 0:
        print(f"[OK] {len(rows)} rows validated. "
              f"Distributions sum to 1(±{args.tolerance}), supports=100 unique & exist in corpus.")
        raise SystemExit(0)
    else:
        print(f"[FAIL] Found {total_errors} issues across {len(rows)} rows.")
        raise SystemExit(3)

if __name__ == "__main__":
    main()

