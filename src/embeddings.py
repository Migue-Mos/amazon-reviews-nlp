from sentence_transformers import SentenceTransformer

def load_embedding_model(
    model_name: str = "all-MiniLM-L6-v2"
):
    return SentenceTransformer(model_name)

def compute_embeddings(
    texts,
    model,
    batch_size: int = 64
):
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=batch_size
    )
    return embeddings
