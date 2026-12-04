# IMDB Movie Review Sentiment Classifier

Classifies a movie review as **positive** or **negative** using classic, explainable NLP:
regex cleaning, TF-IDF features and linear models from scikit-learn. No deep learning and no GPU;
the whole pipeline runs on a laptop in a few minutes.

**Result: 92.6% accuracy / 0.927 F1 on 9,917 unseen reviews**, and a practical finding: the model's
least-confident 10% of predictions hold **48% of all its mistakes**, so a real system could auto-label
the other 90% at **95.7% accuracy** and send only the uncertain reviews to a human.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)

---

## Results

Test set = 20% stratified hold-out (9,917 reviews), never used for tuning.
Hyper-parameters were chosen with 5-fold cross-validation on the training 80% only.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **TF-IDF (1-2 grams) + Linear SVM** | **92.58%** | 91.83% | 93.53% | **0.927** |
| TF-IDF (1-2 grams) + Logistic Regression | 92.36% | 91.67% | 93.25% | 0.925 |
| TF-IDF (1-2 grams) + Naive Bayes | 89.94% | 89.61% | 90.44% | 0.900 |
| Bag-of-Words + Naive Bayes (baseline) | 84.91% | 87.12% | 82.08% | 0.845 |

The best model beats the simple bag-of-words baseline by **7.7 accuracy points**.

![Model comparison](results/model_comparison.png)

### When can the model be trusted?

The SVM's decision score says how sure it is. Splitting the test set into ten equal groups by
confidence shows that mistakes are concentrated where the model is unsure:

| | Share of reviews | Accuracy |
|---|---|---|
| Least-confident 10% (send to a human) | 10% | 64.2% |
| Everything else (auto-label) | 90% | **95.7%** |

![Accuracy by confidence](results/accuracy_by_confidence.png)

### What the model learned

The top-weighted words and word pairs are easy to read, which makes the model easy to explain:

![Top words](results/top_words.png)

Reading the most confident mistakes (`results/confident_mistakes.csv`) shows two main patterns:
reviews whose text is mostly praise but whose star rating (and so label) is low, and reviews that
mostly retell the plot or the film's history instead of giving an opinion. Some of these are arguably
label noise rather than model errors.

---

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `src/prepare_data.py` | Loads all 50,000 reviews, removes **418 exact duplicates**, cleans text with regex (HTML `<br />` tags, URLs, punctuation; expands `n't` -> `not` so negations survive) |
| 2 | `src/train.py` | Stratified 80/20 split, compares 4 models with 5-fold `GridSearchCV`, saves the best model, metrics and plots |
| 3 | `src/error_analysis.py` | Accuracy by confidence decile, plus the most confident mistakes for reading by eye |
| 4 | `src/predict.py` | Classifies any review you type |

Design choices worth noting:

- **Stop-words are kept.** Words like *not* and *no* flip sentiment, so removing them hurts.
- **Bigrams** (word pairs) let the model see *"not good"* and *"waste of"* as single signals.
- **Sublinear TF** (`1 + log(tf)`) stops a word repeated 20 times from dominating a review.
- **De-duplicate before splitting**, so the same review can never appear in both train and test.

---

## Run it yourself

```bash
git clone https://github.com/sarveshkant2003-afk/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Download the Stanford Large Movie Review Dataset (~80 MB) into data/
curl -L -o data/aclImdb_v1.tar.gz https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
tar -xzf data/aclImdb_v1.tar.gz -C data

python src/prepare_data.py        # ~20 s
python src/train.py               # ~2-5 min on a laptop CPU
python src/error_analysis.py      # ~10 s

python src/predict.py "The acting was wooden but the story kept me hooked till the end."
```

## Project layout

```
data/                 dataset goes here (not committed)
src/
  prepare_data.py     load + de-duplicate + clean
  train.py            model comparison with cross-validation
  error_analysis.py   confidence analysis + confident mistakes
  predict.py          command-line prediction
results/              metrics.csv, plots, training logs
models/               best_model.pkl (created by train.py, not committed)
```

## Data

Andrew L. Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011.
[Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/): 50,000 labelled IMDB reviews, 50% positive.
