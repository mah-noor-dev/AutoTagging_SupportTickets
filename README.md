Task 5: Auto Tagging Support Tickets (LLM)

Minimal project to:
- Do **Zero-Shot** tagging with `facebook/bart-large-mnli`
- Do **Few-Shot / Supervised** tagging with TF-IDF + Logistic Regression
- Output **Top-3** tags per ticket

## Data
`data/support_tickets.csv` with columns:
- `id` (int)
- `text` (str)
- `optional_label` (str)  # for supervised demo

## Quickstart
```bash
pip install transformers scikit-learn pandas numpy
Zero-Shot
bash
Copy code
# in notebook
from src.tagger import demo_zero_shot
df = demo_zero_shot("data/support_tickets.csv", k=3)
print(df.head())
Supervised (Few-Shot)
bash
Copy code
from src.tagger import demo_supervised
res = demo_supervised("data/support_tickets.csv", k=3)
print(res["report"])
print(res["preds"].head())
Notes
Zero-shot works without any training; downloads MNLI model on first run.

Supervised uses TF-IDF + Logistic Regression trained on your CSV’s optional_label.

For submission: include notebook outputs (head, metrics) and brief summary.