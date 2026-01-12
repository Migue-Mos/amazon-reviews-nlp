import pandas as pd
import joblib

from src.preprocessing import preprocess_reviews
from src.embeddings import load_embedding_model, compute_embeddings
from src.topic_modeling import train_bertopic
from src.sentiment import vader_sentiment
from src.load import RAW_DIR, PROCESSED_DIR


def main():

    # Load raw data
    df = pd.read_csv(RAW_DIR / "Reviews.csv")

    # Preprocess
    df = preprocess_reviews(df)

    # Embeddings
    embedding_model = load_embedding_model()
    embeddings = compute_embeddings(df["review_text_processed"], embedding_model)

    # Topic modeling
    topic_model, topics = train_bertopic(
    df["review_text_processed"], embeddings
    )
    df["topic"] = topics

    # Sentiment
    df["sentiment_score"] = vader_sentiment(df["review_text_processed"])

    # Save artifacts
    PROCESSED_DIR.mkdir(exist_ok=True)

    df.to_pickle(PROCESSED_DIR / "reviews_enriched.pkl")
    joblib.dump(topic_model, PROCESSED_DIR / "bertopic_model.pkl")
    joblib.dump(embeddings, PROCESSED_DIR / "embeddings.pkl")

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
