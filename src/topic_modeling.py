from hdbscan import HDBSCAN
from bertopic import BERTopic

def train_bertopic(texts, embeddings):
    """
    Train a BERTopic model with a custom HDBSCAN configuration
    to reduce topic fragmentation and improve interpretability.

    Custom HDBSCAN configuration is used to avoid topic over-fragmentation
    and reduce the impact of outlier topics in large-scale datasets.
    """
      
    hdbscan_model = HDBSCAN(
        min_cluster_size=100,  # increase this number for fewer, larger topics
        min_samples=10,
        metric="euclidean",
        prediction_data=False
    )

    topic_model = BERTopic(
        language="english",
        hdbscan_model=hdbscan_model,
        calculate_probabilities=False,  # lighter calculation in RAM
        verbose=True
    )

    topics, _ = topic_model.fit_transform(texts, embeddings)
    return topic_model, topics

