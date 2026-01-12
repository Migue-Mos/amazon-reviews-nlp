import pandas as pd
import re
from bs4 import BeautifulSoup
import spacy

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])


def preprocess_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full text preprocessing pipeline
    """
    df = df.copy()

    df = df.rename(columns={"Score": "rating", "Text": "review_text"})

    # --- Cleaning ---
    def clean_text(text):
        text = BeautifulSoup(str(text), "html.parser").get_text()
        text = text.lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df["review_text_clean"] = df["review_text"].apply(clean_text)

    # --- Tokenization + Lemmatization + Stopwords (ONE pass) ---
    processed_texts = []

    for doc in nlp.pipe(
        df["review_text_clean"], 
        batch_size=1000,
        n_process=1  # IMPORTANT: keep 1 for Windows stability
    ):
        tokens = [
            token.lemma_
            for token in doc
            if token.is_alpha and not token.is_stop
        ]
        processed_texts.append(" ".join(tokens))

    df["review_text_processed"] = processed_texts

    return df

