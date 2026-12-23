"""The two small models that run on this machine's CPU. No API key needed."""
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(ENCODER, device="cpu")
    return lambda texts: model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)


def load_reranker():
    """
    The encoder reads the question and a passage separately. This one reads them
    together, which is slower but more accurate, so it only sees the shortlist.
    """
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(RERANKER, device="cpu")
    return lambda question, texts: model.predict([(question, t) for t in texts], show_progress_bar=False)
