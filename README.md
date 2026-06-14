# Financial Tweet Sentiment Classification — fine-tuned transformers vs classical NLP, with an agentic layer

| | |
|---|---|
| **Course** | Text Mining — Nova IMS |
| **Team** | Adrian Radoi, Giosuè Morelli, Lorenzo Simonazzi (3-person group) |
| **Client (fictitious)** | Meridian Capital — a markets-research desk monitoring real-time sentiment on financial Twitter |

> Transformer fine-tuning needs a GPU (CUDA) or Apple-Silicon MPS. Notebook outputs and report figures are pre-computed, so the work is fully visible on GitHub without re-running anything.

## Overview

Meridian Capital's research desk wants an early read on how the market *feels* about a name before that sentiment shows up in price. A large share of that signal now appears on financial Twitter minutes before it reaches newswires, so the desk needs a model that reads a single tweet and labels it **Bearish, Bullish, or Neutral** reliably enough to feed a monitoring dashboard.

The data is the Twitter Financial News Sentiment dataset (`zeroshot/twitter-financial-news-sentiment`, MIT licence): 9,543 labelled training tweets and 2,388 unlabelled test tweets. It is heavily imbalanced — Neutral 64.7%, Bullish 20.2%, Bearish 15.1% — which makes accuracy misleading: a classifier that always predicts Neutral already scores 0.647 accuracy but only **0.262 macro-F1**. Macro-F1 is therefore the headline metric throughout, and the minority Bearish class (a missed sell signal) is the quality bar that matters most.

The project compares the full spectrum of representations and classifiers on one fair, leakage-safe validation split: TF-IDF and Word2Vec baselines, frozen and fine-tuned transformer encoders, and an embedding fusion of two encoders. It ships a single deployable model that reaches **0.83 macro-F1**, a 15-page report, and a LangChain agent that orchestrates the two transformer classifiers and predictions for the held-out test set.

## Key Concepts Demonstrated

- **Imbalanced multi-class evaluation:** macro-F1 as the headline metric over accuracy, anchored against an explicit predict-always-Neutral baseline (0.647 accuracy / 0.262 macro-F1), with a per-class deep dive focused on minority Bearish recall.
- **Leakage-safe experimental design:** one stratified 80/20 split shared by every experiment; every vectoriser, embedding and scaler fit on train only; SMOTE wrapped inside an `imblearn` Pipeline so oversampling runs per CV fold, never on the held-out fold.
- **Dual-mode preprocessing:** a single `clean_text` function with a *light* mode for transformers (near-raw text) and a *heavy* mode for bag-of-words and embeddings (lowercasing, reduced stop-word list, lemmatization), with a stemming-vs-lemmatization comparison; the heavy pipeline cuts the vocabulary by 60.7% (27,067 → 10,646 tokens).
- **Breadth of feature engineering:** sublinear TF-IDF with unigrams + bigrams, Word2Vec via GloVe-Twitter plus self-trained skip-gram and CBOW (mean-pooled), and contextual transformer embeddings from FinBERT and Twitter-RoBERTa.
- **Partial transformer fine-tuning:** last six encoder layers + a fresh 3-class head unfrozen, AdamW with two learning-rate groups, class-weighted cross-entropy, gradient clipping, `ReduceLROnPlateau`, early stopping and best-checkpoint restore.
- **Domain-vs-register matching:** FinBERT (pre-trained on financial text) against Twitter-RoBERTa (pre-trained on ~124M tweets), showing why encoder choice drives most of the gain.
- **Embedding fusion:** concatenating the two fine-tuned encoders' hidden states (1,536-dim) into a Logistic Regression head for the top macro-F1.
- **Agentic orchestration:** a LangChain ReAct agent (Qwen2.5-7B via Ollama) with three tools, applying explicit routing, escalation and arbitration rules over the two classifiers.

## Repository Structure

```
TM_project/
├── sentiment_experiments.ipynb   # Full experiments: EDA → split → preprocessing → features → all models → agent
├── final_pipeline.ipynb          # Submission pipeline: trains the chosen model on all data, writes predictions
├── report.pdf                    # 15-page written report (sections 1–10)
├── figures/                      # Output folder for experiment plots (regenerated on run; plots are also embedded in the notebook and report)
├── figures_final/                # Output folder for the final pipeline's sanity-check plot
├── requirements.txt              # Python dependencies
├── README.md
└── .gitignore                    # Excludes data, model weights and caches (see "How to Run")
```

## Pipeline at a Glance

| Stage | What it does |
|---|---|
| 1. Data Exploration | Class balance, tweet length, social/finance markers and per-class vocabulary, each translated into a preprocessing or modelling decision. |
| 2. Corpus Split | One stratified 80/20 train/validation split, fixed seed, performed before any fit to prevent leakage. |
| 3. Preprocessing | `clean_text` in light/heavy modes; lemmatization chosen over stemming; vocabulary reduced by 60.7%. |
| 4. Feature Engineering | TF-IDF (uni+bigram), Word2Vec (GloVe / skip-gram / CBOW), frozen FinBERT and Twitter-RoBERTa embeddings; cross-representation control with Logistic Regression. |
| 5. Classification | Traditional ML (LR, Random Forest, MLP) with 10-fold CV and SMOTE; fine-tuned RoBERTa-Twitter and FinBERT; an embedding fusion. |
| 6. Evaluation & Analysis | Macro-F1 ranking, per-class behaviour, generalisation gap, and the final model choice. |
| 7. Agentic Workflow | LangChain agent routing, escalating and arbitrating between the two fine-tuned classifiers. |

## How to Run

1. Install dependencies (Python 3.10+):

   ```bash
   pip install -r requirements.txt
   ```

2. Download the dataset from the [Hugging Face Hub](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) and place `train.csv` / `test.csv` under a local `data/` folder (git-ignored).

3. Open `sentiment_experiments.ipynb` to reproduce the full study, or `final_pipeline.ipynb` to train the chosen model and regenerate `pred_xx.csv`.

4. The agentic section needs a local [Ollama](https://ollama.com) server with the `qwen2.5:7b` model pulled.

> Transformer fine-tuning is the slow part and benefits from a GPU; on CPU it is impractical. All notebook outputs and report figures are already committed, so the results can be inspected without running anything. Model weights and the raw dataset are excluded from version control.

## Results

Fine-tuned transformers clearly beat the classical models: the **embedding fusion** reaches the top validation **macro-F1 of 0.834**, with **fine-tuned RoBERTa-Twitter at 0.828** just behind, both roughly eight points above the best TF-IDF model (Logistic Regression, 0.746) and far above the 0.262 baseline. RoBERTa-Twitter is selected as the single deployable model because it has the strongest minority-class score (Bearish F1 = 0.781), is one self-contained model rather than a two-encoder ensemble, and trails the fusion by a margin well within single-split noise. The final pipeline fine-tunes it on the full labelled set and writes the test predictions.
