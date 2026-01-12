from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Download VADER lexicon if not already present
nltk.download("vader_lexicon")

def vader_sentiment(texts):
    sia = SentimentIntensityAnalyzer()
    return [sia.polarity_scores(t)["compound"] for t in texts]
