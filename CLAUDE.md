# Text Mining Project — Claude Code Context File

> **Read this file first before making any change to the project.**
> It contains the complete context: goals, data facts, established conventions,
> current status, and the end-to-end workflow. Every decision here was derived
> from the data (see §1.7 of the notebook) or from the course guidelines.

---

## 1. Project Overview

| Field | Value |
|---|---|
| Course | Text Mining — Spring Semester 2025/2026 |
| Institution | NOVA IMS, Universidade Nova de Lisboa |
| Task | 3-class sentiment classification of financial tweets |
| Labels | `0 = Bearish`, `1 = Bullish`, `2 = Neutral` |
| Deadline | 15 June 2026, 23:59 (Moodle submission) |
| Submission folder | `group_xx.zip` containing all files listed in §4 |

**Goal.** Given a financial tweet, predict whether it expresses a Bearish (0),
Bullish (1), or Neutral (2) market attitude. This is a supervised multi-class
classification problem solved with NLP techniques.

---

## 2. Dataset

| Property | Value |
|---|---|
| Name | Twitter Financial News Sentiment |
| Source | `zeroshot/twitter-financial-news-sentiment` (HuggingFace, MIT licence) |
| Train file | `data/train.csv` — 9 543 rows, columns: `text`, `label` |
| Test file | `data/test.csv` — 2 388 rows, columns: `id`, `text` (no label) |
| Citation | Cite as dataset source in the report |

> ⚠️ The handout states the test set has 299 rows — the real file has **2 388**.
> We proceed with the actual file and flag the discrepancy in the report.

> ⚠️ The true test labels exist publicly (HuggingFace validation split).
> **Do not look them up.** Build a genuine classifier.

### Key data facts (derived from EDA in §1)

| Observation | Implication |
|---|---|
| Neutral 64.7% / Bullish 20.2% / Bearish 15.1% | **Macro-F1** is the headline metric; accuracy is misleading (baseline = 0.647) |
| Bearish is the minority class | Focus on Bearish **recall** as quality signal |
| Median 11 words, max 32, p95 = 21 | `max_length ≈ 64` tokens for transformers; averaging less lossy |
| URLs in 46.8% of tweets | Remove — pure noise (`t.co` shortlinks) |
| Digits/percentages in 65.5% | Normalise to `<num>` / `<pct>` — do NOT delete (carry financial signal) |
| Cashtags `$TICKER` in 15% | Normalise to `<ticker>` — presence matters more than identity |
| Mentions `@user` in 3.1% | Replace with `<user>` |
| Ellipsis `…` in 16.4% | Tweets truncated by API — nothing to fix |
| "cut/downgrade" → Bearish; "beat/raise" → Bullish | Use **reduced stoplist** — keep directional words |
| Bigrams discriminate ("price target", "cuts to") | Enable `ngram_range=(1,2)` in TF-IDF |

---

## 3. Repository Structure

```
text_mining_project/
├── data/
│   ├── train.csv              ← 9 543 labelled tweets
│   └── test.csv               ← 2 388 tweets (no label) — submission target
│
├── figures/                   ← all charts (.png), one subfolder per section
│   ├── 01_exploration/
│   ├── 02_split/
│   ├── 03_preprocessing/
│   ├── 04_features/
│   ├── 05_models/
│   └── 06_evaluation/
│
├── results/                   ← all tabular artefacts (.csv), same structure
│   ├── 01_exploration/
│   ├── 02_split/
│   ├── 03_preprocessing/
│   ├── 04_features/
│   ├── 05_models/
│   └── 06_evaluation/
│
├── models/                    ← serialized trained models (filled from §5 onward)
│
├── tm_tests_xx.ipynb          ← ALL experiments (this is the main working notebook)
├── tm_final_xx.ipynb          ← single pipeline, single best model (to be created)
├── pred_xx.csv                ← test predictions: columns id, label (2 388 rows)
├── report_xx.pdf              ← PDF report, max 15 pages
├── requirements.txt           ← project dependencies
├── CLAUDE.md                  ← this file
└── README.md
```

---

## 4. Deliverables (per handout)

| File | Description |
|---|---|
| `tm_tests_xx.ipynb` | All experiments, follows §0–§8 structure |
| `tm_final_xx.ipynb` | One pipeline, one model, ready to run end-to-end |
| `pred_xx.csv` | `id,label` — 2 388 predictions on test set |
| `report_xx.pdf` | Max 15 pages; each extra page = −0.5 pt penalty |

> Replace `xx` with your group number throughout.

---

## 5. Established Conventions — follow these in every new cell

### 5.1 Global variables (defined in §0, available everywhere)

```python
SEED       = 42                                    # fixed on random, numpy, torch, tf
LABELS     = {0: "Bearish", 1: "Bullish", 2: "Neutral"}
LABEL_ORDER = [0, 1, 2]
PALETTE    = {0: "#d1495b", 1: "#2a9d8f", 2: "#8d99ae"}  # red/green/grey
DATA_DIR   # Path to data/ folder (resolved automatically)
PROJECT_ROOT = Path.cwd()
FIG_DIR    = PROJECT_ROOT / "figures"
RES_DIR    = PROJECT_ROOT / "results"
MODEL_DIR  = PROJECT_ROOT / "models"
```

### 5.2 Saving helpers (defined in §0, use in every section)

```python
save_fig(fig, section, name, dpi=150)
# saves to figures/<section>/<name>.png

save_table(df, section, name, index=False)
# saves to results/<section>/<name>.csv
```

Always call `save_fig` BEFORE `plt.show()`, never after (show clears the figure).

### 5.3 Section names for saving

| Section | String to pass to save_fig / save_table |
|---|---|
| §1 Exploration | `"01_exploration"` |
| §2 Split | `"02_split"` |
| §3 Preprocessing | `"03_preprocessing"` |
| §4 Feature Engineering | `"04_features"` |
| §5 Models | `"05_models"` |
| §6 Evaluation | `"06_evaluation"` |

### 5.4 Results registry (to be created in §5)

Every model appended to a shared list for consistent comparison in §6:

```python
results = []
# after each model:
results.append({
    "model": "LogisticRegression",
    "features": "tfidf",
    "accuracy": ...,
    "f1_macro": ...,          # ← headline metric
    "f1_bearish": ...,        # ← minority class focus
    "f1_bullish": ...,
    "f1_neutral": ...,
    "core_or_extra": "core"
})
```

### 5.5 clean_text() modes

```python
clean_text(text, mode='heavy')   # BoW / TF-IDF / Word2Vec
clean_text(text, mode='light')   # Transformer encoders
```

**Both modes** apply: URL removal, `$TICKER→<ticker>`, `@user→<user>`,
percentages→`<pct>`, numbers→`<num>`, ellipsis/HTML cleanup.

**Heavy mode only** adds: lowercasing, punctuation removal, tokenisation,
reduced stopwords (keep directional words), lemmatization.

### 5.6 Markdown cells

- Language: **English only**
- Every code cell must be preceded by a markdown cell explaining the WHY
- Every observation must end with a concrete consequence for later sections
- Extra work must be clearly labelled `**[EXTRA]**` in markdown

### 5.7 Imports

All imports live in §0. Never add `import` statements in later cells.
If a new library is needed, add it to the §0 imports cell AND to `requirements.txt`.

---

## 6. End-to-End Workflow

The notebook is structured so that **every section produces artefacts consumed
by the next**. This is the full contract:

```
§0 Setup
  └─produces─► SEED, LABELS, PALETTE, save_fig, save_table, DATA_DIR

§1 Data Exploration          [DONE ✅]
  └─produces─► df_train, df_test, preprocessing decisions table (§1.7)

§2 Corpus Split              [PROMPTED — in progress]
  └─produces─► X_tr_raw, X_val_raw, y_tr, y_val (stratified 80/20)
               cv_folds (StratifiedKFold, n_splits=5)

§3 Preprocessing             [PROMPTED — in progress]
  └─produces─► clean_text(text, mode)
               X_tr_heavy, X_val_heavy, X_tr_light, X_val_light
               X_test_heavy, X_test_light

§4 Feature Engineering
  └─consumes─► heavy text (§4A BoW/TF-IDF, §4B Word2Vec)
               light text (§4C Transformer CLS embeddings)
  └─produces─► FEATURES dict: {"tfidf": ..., "emb": ..., "cls": ...}
               Rule: fit ONLY on X_tr_*, then transform val and test

§5 Classification Models
  └─consumes─► FEATURES dict + y_tr, y_val
  └─produces─► results registry (list of dicts, see §5.4)
               trained models + val predictions

§6 Evaluation & Analysis
  └─consumes─► results registry
  └─produces─► comparison table sorted by f1_macro
               confusion matrices, per-class analysis
               BEST_CONFIG (the winning model for §8)

§7 Agentic Workflow          [EXTRA]
  └─consumes─► ≥2 trained models from §5
  └─produces─► LangChain agent demo with non-trivial orchestration

§8 Test Prediction & Export
  └─consumes─► BEST_CONFIG
  └─produces─► pred_xx.csv (id, label) — 2 388 rows
```

---

## 7. Section-by-Section Plan

### §4 — Feature Engineering (5.5 pt)

| Sub-section | Technique | Mode | Status |
|---|---|---|---|
| §4A | CountVectorizer (BoW) | heavy | todo |
| §4A | TfidfVectorizer ngram=(1,2), sublinear_tf | heavy | todo |
| §4B | Word2Vec trained on corpus | heavy | todo |
| §4B | GloVe pretrained (gensim) + averaging | heavy | todo |
| §4C | CLS embeddings from BERT/FinBERT | light | todo |
| §4C *(extra)* | CLS embeddings from a second encoder | light | todo (extra) |

### §5 — Classification Models (4.5 pt)

| Sub-section | Model | Features | Core/Extra |
|---|---|---|---|
| §5A | Logistic Regression (`class_weight='balanced'`) | tfidf | core |
| §5A | MLP (`class_weight` via sample_weight) | tfidf + emb | core |
| §5A | KNN, Naive Bayes | tfidf | core |
| §5A | RandomForest, XGBoost | tfidf + emb | **extra** |
| §5B | Zero-shot pipeline (FinBERT) | raw | core |
| §5B | CLS embeddings → Logistic Regression | cls | core |
| §5B | Fine-tune DistilBERT-base | — | **extra** |
| §5B | Fine-tune FinBERT (`ProsusAI/finbert`) | — | **extra** |
| §5C | Bidirectional LSTM (Lab 3) | emb | optional |
| §5D | Decoder few-shot (causal LM, Lab 5) | prompt | **extra** |

> **Strategic note.** FinBERT (`ProsusAI/finbert`) outputs positive/negative/neutral
> which maps directly to Bullish/Bearish/Neutral. Its zero-shot performance on this
> corpus will be strong. Fine-tuned FinBERT is the likely leaderboard winner.

### §7 — Agentic Workflow (Extra Challenge 2, +1.5 pt)

LangChain conversational agent (from Lab 5) that performs a **non-trivial decision**:
route tweets to different models based on content, compare classifier outputs, or
automate evaluation on a batch. A single LLM prompt without tool use does NOT qualify.
Reference: Yao et al. 2022 (ReAct).

---

## 8. Core vs Extra — what needs literature citations

| Work | Type | Citation needed |
|---|---|---|
| BoW / TF-IDF / stopwords / lemmatization / KNN / LogReg / MLP | **Core** (seen in class) | No |
| Word2Vec / GloVe | **Core** (Lab 2) | No |
| LSTM bidirectional | **Core** (Lab 3) | No |
| Transformer pipeline + CLS embeddings | **Core** (Lab 4) | No |
| Decoder few-shot classification | **Core** (Lab 5) | No (but cite Brown 2020 for depth) |
| RandomForest / XGBoost | **Extra** | Chen & Guestrin 2016 |
| Fine-tuning with HF Trainer | **Extra** | Devlin et al. 2019 |
| FinBERT as domain encoder | **Extra** | Araci 2019 |
| Agentic workflow / tool use | **Extra** | Yao et al. 2022 |
| Class imbalance handling (SMOTE) | **Extra** | Chawla et al. 2002 |

> Rule from the handout: any extra work **must be clearly labelled in the PDF report**
> or it will not be counted. Use `**[EXTRA]**` in notebook markdown cells too.

---

## 9. Bibliography Starter

```
Vaswani et al. (2017). Attention Is All You Need. NeurIPS.
Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers.
  NAACL. arXiv:1810.04805
Sanh et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108
Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692
Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.
  arXiv:1908.10063  ← domain encoder for this project
Malo et al. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.
  JASIST.  ← Financial PhraseBank (FinBERT training data)
Mikolov et al. (2013). Distributed Representations of Words and Phrases. NeurIPS.
Pennington et al. (2014). GloVe: Global Vectors for Word Representation. EMNLP.
Hochreiter & Schmidhuber (1997). Long Short-Term Memory. Neural Computation.
Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System. KDD.
Chawla et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. JAIR.
Brown et al. (2020). Language Models are Few-Shot Learners (GPT-3). NeurIPS.
Yao et al. (2022). ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629
Dataset: zeroshot/twitter-financial-news-sentiment. HuggingFace. MIT licence.
```

---

## 10. Grading Rubric

| Criterion | Points | Section |
|---|---|---|
| Data Exploration | 2.00 | §1 |
| Corpus Split | 0.50 | §2 |
| Data Preprocessing (≥4 techniques) | 3.00 | §3 |
| Feature Engineering (BoW + W2V + Transformer) | 5.50 | §4 |
| Classification (≥2 Traditional + ≥2 Transformer) | 4.50 | §5 |
| Evaluation (Precision/Recall/Accuracy/F1) | 1.50 | §6 |
| **Core total** | **17.00** | |
| Extra: +0.5 per additional Transformer encoder (max 2) | +1.00 | §4 |
| Extra: decoder model for classification | +1.00 | §5D |
| Extra: agentic AI workflow | +1.50 | §7 |
| Extra Challenge 1: leaderboard (1st/2nd/3rd) | +1.00/0.50/0.25 | §8 |
| **Max (capped at 20)** | **20.00** | |

> Penalties: late submission −1.0 pt per half-day; report >15 pages −0.5 pt per page;
> non-compliant delivery −1.0 pt.

---

## 11. Python Environment

```bash
# Create and activate
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install
pip install -r requirements.txt

# Register Jupyter kernel
python -m ipykernel install --user \
    --name text-mining \
    --display-name "Python (Text Mining)"

# Launch
jupyter lab tm_tests_xx.ipynb
```

**Kernel to use in the notebook:** `Python (Text Mining)`
**Python version:** 3.11+
**Key libraries:** scikit-learn, gensim, transformers, datasets, accelerate,
langchain, langchain-community, langchain-huggingface, nltk, wordcloud, xgboost

---

## 12. Current Status

| Section | Status | Notes |
|---|---|---|
| §0 Setup & Config | ✅ Done | SEED, LABELS, PALETTE, save_fig, save_table, DATA_DIR |
| §1 Data Exploration | ✅ Done | 4 figures + 6 tables saved in figures/01_exploration/ and results/01_exploration/ |
| §2 Corpus Split | 🔄 In progress | Prompted to Claude Code |
| §3 Preprocessing | 🔄 In progress | Prompted to Claude Code |
| §4 Feature Engineering | ⬜ Todo | Awaits §3 outputs |
| §5 Classification Models | ⬜ Todo | Awaits §4 outputs |
| §6 Evaluation | ⬜ Todo | Awaits §5 results registry |
| §7 Agent (extra) | ⬜ Todo | Awaits ≥2 trained models from §5 |
| §8 Test Export | ⬜ Todo | Awaits BEST_CONFIG from §6 |
| `tm_final_xx.ipynb` | ⬜ Todo | Built last, from winning §6 config |

---

## 13. How to Work with This Project

When asking Claude Code to implement a new section, always:

1. **Reference this file** — Claude Code reads CLAUDE.md automatically.
2. **State which section** you are implementing (e.g., "implement §4A").
3. **Name the artefacts** the new section must consume (from the workflow table above)
   and produce (so the contract is clear).
4. **Remind the saving convention** if the section generates figures or tables.
5. **Specify core vs extra** — extra cells must have `**[EXTRA]**` in their markdown header.
6. **Ask for zero errors** — always request `Restart & Run All` as final verification.
