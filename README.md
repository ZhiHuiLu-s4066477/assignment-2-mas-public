# ISYS3476 Assignment 2: MAS — Multi-Agent Survey System  
**Intrinsic Evaluation and Reranking Implementation**

**Author:** Zhi Hui Lu (S4066477)  


This repository implements and evaluates an **Automatic Survey (MAS)** system that performs document retrieval, reranking, and zero-shot classification over survey questions.  
It supports both **BM25** and **dense fusion** retrieval, with optional **Together AI reranking** and intrinsic evaluation for model quality checking.


---

### 1. Create Environment
```bash
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Build Indexes
```bash
python -m index.build config.yaml --api_key <YOUR_TOGETHER_API_KEY>
```
This step:
- Builds the **Whoosh BM25 index** from `documents.jsonl`
- Optionally builds the **dense FAISS index** if enabled in `config.yaml`

### 3. Generate Probes
```bash
python -m probes.make_probes --config config.yaml
```
Creates intrinsic probe sets for both **ranker** and **classifier**:
- `data/probes/ranker_15.jsonl`
- `data/probes/classifier_15.jsonl`

### 4. Run Intrinsic Evaluation
```bash
python -m intrinsic_eval --config config.yaml --api_key <YOUR_TOGETHER_API_KEY>
```
Evaluates ranker (BM25 and reranked) and classifier components.  
Outputs metrics to console and saves results (JSON + TXT) to the directory set in `run.intrinsic.out_dir`.

### 5. Generate Submission (Optional)
```bash
python -m mas_survey.run --config config.yaml --api_key <YOUR_TOGETHER_API_KEY>
```
Creates the submission CSV at:
```
./artifacts/submission_js.csv
```

---

## Repository Structure

```
.
├── config.yaml                # All runtime and retrieval parameters
├── requirements.txt
│
├── index/
│   └── build.py               # Builds sparse & dense indexes
│
├── probes/
│   └── make_probes.py         # Generates intrinsic probes
│
├── mas_survey/
│   ├── run.py                 # Main retrieval + prediction pipeline
│   └── intrinsic_eval.py      # Intrinsic ranker/classifier evaluation
│
├── data/
│   ├── mini_documents.jsonl           # Mini corpus (subset for quick runs)
│   ├── documents.jsonl                # Full corpus (Kaggle; not committed)
│   ├── id_to_embedding.npz            # Pre-computed dense embeddings
│   │
│   ├── dev/
│   │   ├── mini_dev.json              # Development questions (mini)
│   │   ├── dev.json                   # Full development set
│   │   ├── test.json                  # Final (hidden) test set for submission
│   │   └── dev_groundtruth.json       # Gold distributions for intrinsic eval
│   │
│   └── probes/
│       ├── ranker_15.jsonl            # Ranker intrinsic probes
│       └── classifier_15.jsonl        # Classifier intrinsic probes
│
└── artifacts/
    ├── index/                         # Built Whoosh + FAISS indexes
    ├── final_kaggle_submission         # Output submission file (CSV)
    └── reports/                       # Intrinsic evaluation results (JSON + TXT)
```
NOTE: 
The full dataset files — documents.jsonl and id_to_embedding.npz — are excluded from the remote GitHub Classroom repository due to their large size.
These files must be manually added to the data/ directory before running the system in full mode.
The repository includes mini versions (mini_documents.jsonl, mini_dev.json) for CPU-only quick tests.
---

## Config Overview (`config.yaml`)

| Section | Key | Purpose |
|----------|-----|----------|
| `mode` | `mini` / `full` | Controls dataset size |
| `index.sparse` | BM25 params (`k1`, `b`) + preprocessing | Whoosh retrieval settings |
| `index.dense` | `enabled`, `normalize`, `engine` | Dense vector search settings |
| `retrieve.rerank` | `enabled`, `provider`, `model`, `top_n` | Reranking configuration |
| `predict.method` | `keyword_vote`, `together_zero_shot`, or `blend_zs_keyword` | Classifier mode |
| `run.intrinsic.out_dir` | path | Directory for intrinsic eval results |

---

## Evaluation Metrics

### **Ranker**
- **MRR@k** – Mean Reciprocal Rank  
- **Recall@10 / Recall@50** – Coverage of gold docs  
- **Hit Rate** – Fraction with ≥1 correct doc in top-k  
- **Pearson(invrank, found@k)** – Correlation indicator  

### **Classifier**
- **Accuracy** – Correctly predicted gold option across probes  

Results are saved as:
- `results_<timestamp>.json`
- `results_<timestamp>.txt`
- `latest.json`

---

## API Key Note

If `retrieve.rerank.enabled: true`,  
you must pass your **Together API key** via:
```bash
python -m intrinsic_eval --config config.yaml --api_key <YOUR_KEY>
```
or set the environment variable:
```bash
export TOGETHER_API_KEY=<YOUR_KEY>
```

---

## Submission Schema

**CSV header (exact):**
```
question,distribution,supports
```

- `distribution` — JSON object mapping each option string to probabilities that **sum to 1.0 ± 1e-6**  
- `supports` — JSON array of **unique document IDs**

> On full dataset runs: 100 supports per question.
> On mini runs: still targets 100 by default (configurable); may be lower if the mini corpus is small.

---

## Key Features

- Deterministic, reproducible retrieval (seeded)
- Modular index, probe, and evaluation pipeline
- Supports BM25-only, dense-only, fused, and reranked retrieval
- Works fully offline except rerank (Together API)
- CPU-only; compatible with Python 3.9+

---

## Typical Usage Summary

| Step | Command | Output |
|------|----------|--------|
| Build Index | `python -m index.build config.yaml --api_key <YOUR_KEY>` | Whoosh/FAISS indexes |
| Make Probes | `python -m probes.make_probes --config config.yaml` | Ranker/classifier probe files |
| Intrinsic Eval | `python -m mas_survey.intrinsic_eval --config config.yaml --api_key <YOUR_KEY>` | Metrics + JSON/TXT summary |
| Full Run | `python -m mas_survey.run --config config.yaml --api_key <YOUR_KEY>` | submission.csv |

---

## Credits

Developed as part of **RMIT COSC Assignment 2 — Multi-Agent Survey System**,  
implementing intrinsic evaluation, reranking, and zero-shot prediction using **Whoosh**, **FAISS**, and **Together API**.


## Decalaration of Generative AI Use
I declare that I used generative AI (ChatGPT) in this assignment for concept explanation, 
code debugging, and method suggestions (e.g., keyword vote method and intrinsic evaluation method). 
I also used it to help draft and refine the README document, docstrings, and report phrasing 
and formatting in Overleaf.
All coding, experiments, and system design are entirely my own work.


## References
Chapman, M. H., & contributors. (n.d.). Whoosh: Fast, featureful full-text indexing and searching in Python [Computer software]. Retrieved October 18, 2025, from https://whoosh.readthedocs.io

Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. Nature, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Meta. (n.d.). FAISS (Facebook AI Similarity Search) [Computer software]. Retrieved October 18, 2025, from https://faiss.ai

OpenAI. (2025). ChatGPT (GPT-5) [Large language model]. Retrieved October 18, 2025, from https://chat.openai.com

Python Software Foundation. (2025). Python (Version 3.9) [Computer software]. https://www.python.org

Simonov, K., & contributors. (n.d.). PyYAML [Computer software]. Retrieved October 18, 2025, from https://pyyaml.org

Together AI. (2025). Together API (v1) [Computer software]. Retrieved October 18, 2025, from https://api.together.xyz