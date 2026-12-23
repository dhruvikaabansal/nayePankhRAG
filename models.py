"""
The two small models that run on this machine's CPU. No API key needed.

They run on ONNX Runtime instead of PyTorch: the same models and the same
results, with a much smaller install, so the app fits on free hosting.
"""
import numpy as np

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BATCH = 32


def load(name, max_length):
    """Returns a function that runs the model on a list of texts, or of (text, text) pairs."""
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(name, "tokenizer.json"))
    tokenizer.enable_truncation(max_length)
    tokenizer.enable_padding()
    model = onnxruntime.InferenceSession(hf_hub_download(name, "onnx/model.onnx"), providers=["CPUExecutionProvider"])
    wanted = {i.name for i in model.get_inputs()}

    def run(texts):
        tokens = tokenizer.encode_batch(texts)
        inputs = {"input_ids": [t.ids for t in tokens], "attention_mask": [t.attention_mask for t in tokens],
                  "token_type_ids": [t.type_ids for t in tokens]}
        inputs = {key: np.array(value, dtype=np.int64) for key, value in inputs.items() if key in wanted}
        return model.run(None, inputs)[0], inputs["attention_mask"]

    return run


def batches(items):
    return (items[i:i + BATCH] for i in range(0, len(items), BATCH))


def load_encoder():
    run = load(ENCODER, max_length=256)

    def encode(texts):
        vectors = []
        for batch in batches(list(texts)):
            output, mask = run(batch)
            # A text's vector is the average of its words, leaving out the padding.
            vectors.append((output * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True))
        return np.concatenate(vectors)

    return encode


def load_english():
    """The whole words in the encoder's vocabulary, about 20,000 common ones. Word endings start with ##."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    vocabulary = Tokenizer.from_file(hf_hub_download(ENCODER, "tokenizer.json")).get_vocab()
    return frozenset(w for w in vocabulary if w.isascii() and w.isalpha())


def load_reranker():
    """
    The encoder reads the question and a passage separately. This one reads them
    together, which is slower but more accurate, so it only sees the shortlist.
    """
    run = load(RERANKER, max_length=512)

    def rerank(question, texts):
        return np.concatenate([run(batch)[0].reshape(-1) for batch in batches([(question, t) for t in texts])])

    return rerank
