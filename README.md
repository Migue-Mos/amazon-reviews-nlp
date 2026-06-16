# Customer Feedback NLP

Project to analyze customer reviews using natural language processing: text cleaning, embeddings, topic modeling with BERTopic, and sentiment analysis.

## Description

This repository processes user reviews and produces:

- Preprocessed text with cleaning, lemmatization, and stopword removal.
- Sentence embeddings using `sentence-transformers`.
- Topic modeling with `BERTopic` and HDBSCAN clustering.
- Sentiment scores using VADER.

The main pipeline is located in `main.py` and saves output to `data/processed/`.

## Project Structure

- `main.py` - Main pipeline orchestrator.
- `requirements.txt` - Project dependencies.
- `data/raw/Reviews.csv` - Original review dataset.
- `data/processed/` - Pipeline outputs.
- `notebooks/` - Exploration, preprocessing, baseline models, embeddings, sentiment analysis, and temporal analysis.
- `src/`
  - `load.py` - Data path definitions.
  - `preprocessing.py` - Text cleaning and transformation.
  - `embeddings.py` - Embedding model loading and computation.
  - `topic_modeling.py` - BERTopic training.
  - `sentiment.py` - Sentiment scoring with VADER.
  - `utils.py` - Utility functions.

## Requirements

Install the environment packages:

```bash
pip install -r requirements.txt
```

It is also recommended to download the spaCy model:

```bash
python -m spacy download en_core_web_sm
```

## Running the Project

Run the main pipeline with:

```bash
python main.py
```

The script performs the following steps:

1. Loads data from `data/raw/Reviews.csv`.
2. Preprocesses the text.
3. Computes review embeddings.
4. Trains a BERTopic model.
5. Computes sentiment scores.
6. Saves results to `data/processed/`.

## Generated Outputs

- `data/processed/reviews_enriched.pkl` - DataFrame with processed text, topics, and sentiment.
- `data/processed/bertopic_model.pkl` - Trained BERTopic model.
- `data/processed/embeddings.pkl` - Computed embeddings.

## Notebooks

The available notebooks allow step-by-step exploration and development:

- `01_eda_text.ipynb` - Exploratory text analysis.
- `02_preprocessing.ipynb` - Review preprocessing.
- `03_baseline_models.ipynb` - Baseline ML/NLP models.
- `04_embeddings_bertopic.ipynb` - Embeddings and BERTopic.
- `05_sentiment_analysis.ipynb` - Sentiment analysis.
- `06_temporal_analysis.ipynb` - Temporal analysis of reviews.

## Notes

- `src/preprocessing.py` uses `spacy` for tokenization and lemmatization.
- `src/topic_modeling.py` configures `HDBSCAN` to reduce topic fragmentation.
- `src/sentiment.py` downloads the VADER lexicon automatically at runtime.

## Contact

Project created as a customer feedback analysis demo using NLP techniques in Python.
