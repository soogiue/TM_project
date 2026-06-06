# Text Mining — Financial Tweet Sentiment Classification

An end-to-end NLP pipeline that classifies the sentiment of finance-related
tweets, comparing transformer-based classifiers against a few-shot decoder
approach, and wrapping the best model in an agentic LangChain workflow.

Course project for **Text Mining** — MSc in Data Science & Advanced Analytics,
NOVA IMS.

---

## Overview

The pipeline takes raw financial tweets and predicts their sentiment
(e.g. *positive / neutral / negative*). It covers the full text-mining workflow:
exploratory analysis, preprocessing, model training and evaluation, and a final
agentic layer that orchestrates the classifier through natural-language calls.

Three modelling strategies are compared:

1. **FinBERT** — a transformer pre-trained on financial text, fine-tuned on the
   task domain.
2. **DistilBERT** — a lighter general-purpose transformer, used as an
   efficiency-oriented baseline.
3. **Few-shot decoder** — a generative model prompted with a handful of labelled
   examples, with no task-specific training.

A **LangChain agentic workflow** then exposes the chosen model as a tool the
agent can call to classify new text on demand.

## Repository structure

```
text_mining/
├── tm_final_xx.ipynb        # Main notebook: EDA → preprocessing → models → agent
├── tm_tests_xx_fixed.ipynb  # Working/experimental notebook
├── figures/                 # Plots used in the report
├── requirements.txt         # Python dependencies
├── CLAUDE.md                # Project context notes
├── README.md
└── .gitignore
```

> **Note on data and models** — Datasets and model weights are intentionally
> excluded from version control (see `.gitignore`). They are too large for
> GitHub and are not redistributed here. Place your data under `data/` locally;
> the notebook expects it there.

## Pipeline

- **EDA** — class distribution, text length, vocabulary inspection.
- **Splitting** — stratified train/validation/test split to preserve class
  balance.
- **Preprocessing** — two selectable modes (a lighter mode for transformers and
  a more aggressive mode for classical/baseline steps), so each model gets the
  input it expects.
- **Modelling** — FinBERT and DistilBERT fine-tuning + few-shot decoder
  classification.
- **Evaluation** — accuracy and macro-F1 across models, with a per-class
  breakdown.
- **Agentic layer** — a LangChain agent that calls the classifier as a tool.

## Setup

> Tested on macOS with Apple Silicon (MPS). No CUDA required — the notebook
> falls back to MPS/CPU automatically.

```bash
# 1. Clone
git clone https://github.com/<your-username>/text_mining.git
cd text_mining

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

If you are on Apple Silicon and hit device errors, make sure PyTorch picks the
MPS backend:

```python
import torch
device = "mps" if torch.backends.mps.is_available() else "cpu"
```

## Usage

1. Put the dataset under `data/` (the path is set near the top of the notebook).
2. Open the notebook:
   ```bash
   jupyter notebook tm_final_xx.ipynb
   ```
3. Run the cells top to bottom. The agentic section at the end requires the
   relevant API key(s) — set them via a `.env` file (which is git-ignored):
   ```
   # .env
   HUGGINGFACEHUB_API_TOKEN=your_token_here
   ```

## Results

| Model           | Accuracy | Macro-F1 |
|-----------------|----------|----------|
| FinBERT         | _TODO_   | _TODO_   |
| DistilBERT      | _TODO_   | _TODO_   |
| Few-shot decoder| _TODO_   | _TODO_   |

> Fill in the final numbers from your evaluation run.

## Tech stack

- Python
- PyTorch (MPS backend)
- Hugging Face Transformers
- LangChain
- scikit-learn, pandas, NumPy

## Authors

- Lorenzo — _add teammates here if it's a group submission_

## License

For academic / educational use.
