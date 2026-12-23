"""
Finding the right passages.

Two searches run side by side, because they fail on different questions:

- Meaning search compares embeddings. It finds "get my money back" when the
  text says "refund", but it is vague about names, phone numbers and codes.
- Word search (BM25) counts shared words. It is exact about names and numbers,
  but blind to synonyms.

Their two rankings are merged, and an optional reranker then reads the question
and each surviving passage together to put the best ones first.
"""
import re
from collections import Counter, defaultdict

import numpy as np

STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in is it its me my of on "
    "or our she he so than that the their them then there these they this those to was we were what when where which "
    "who whom whose why will with would you your".split()
)


def words(text, stopwords=STOPWORDS):
    """Lower-case words, with a plain plural 's' removed so 'schools' finds 'school'."""
    found = re.findall(r"[a-z0-9]+", text.lower().replace(",", ""))
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in found if w not in stopwords]


class WordIndex:
    """BM25, the ranking formula behind Elasticsearch, in its standard form."""

    def __init__(self, texts, k1=1.5, b=0.75):
        counts = [Counter(words(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=float)
        average = lengths.mean() or 1.0
        self.size = len(texts)

        # word -> the passages it is in, and how much it adds to each score
        postings = defaultdict(list)
        for i, count in enumerate(counts):
            for word, times in count.items():
                postings[word].append((i, times))
        self.postings = {}
        for word, found in postings.items():
            ids = np.array([i for i, _ in found])
            times = np.array([t for _, t in found], dtype=float)
            rarity = np.log(1 + (self.size - len(ids) + 0.5) / (len(ids) + 0.5))
            damped = times * (k1 + 1) / (times + k1 * (1 - b + b * lengths[ids] / average))
            self.postings[word] = (ids, rarity * damped)

    def scores(self, query):
        total = np.zeros(self.size)
        for word in set(words(query)):
            if word in self.postings:
                ids, weights = self.postings[word]
                total[ids] += weights
        return total


def unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


def fuse(rankings, k=60):
    """
    Reciprocal rank fusion: a passage earns 1 / (k + its place) from each list.
    Only places are used, because BM25 scores and cosine similarities are on
    different scales and cannot be added.
    """
    earned = defaultdict(float)
    for ranking in rankings:
        for place, i in enumerate(ranking, start=1):
            earned[int(i)] += 1 / (k + place)
    return sorted(earned, key=earned.get, reverse=True)


# About three pages. A document this short is given to the model whole.
SMALL = 12


class Searcher:
    """
    passages  list of dicts with 'title' and 'text'
    encode    list of strings -> array of embeddings
    rerank    optional: (question, list of strings) -> one score per string
    """

    def __init__(self, passages, encode, rerank=None, vectors=None):
        self.passages = passages
        self.encode = encode
        self.rerank = rerank
        texts = [self.full_text(p) for p in passages]
        self.vectors = unit(encode(texts) if vectors is None else vectors)
        self.word_index = WordIndex(texts)

    @staticmethod
    def full_text(passage):
        """The document title gives a paragraph its context: 'it reached 4,000 people'."""
        return f"{passage['title']}\n{passage['text']}"

    def search(self, question, top=5, pool=20, mode="hybrid"):
        """
        Best passages first. mode is 'meaning', 'words' or 'hybrid', so the
        evaluation can switch parts off and show what each one adds.
        """
        by_meaning = self.vectors @ unit(self.encode([question]))[0]
        by_words = self.word_index.scores(question)
        meaning_order = np.argsort(-by_meaning, kind="stable")[:pool]
        word_order = [i for i in np.argsort(-by_words, kind="stable")[:pool] if by_words[i] > 0]

        order = {"meaning": lambda: [int(i) for i in meaning_order],
                 "words": lambda: [int(i) for i in word_order],
                 "hybrid": lambda: fuse([meaning_order, word_order])}[mode]()[:pool]

        reranked = {}
        if self.rerank and order:
            scores = self.rerank(question, [self.full_text(self.passages[i]) for i in order])
            reranked = {i: float(s) for i, s in zip(order, scores, strict=True)}
            order = sorted(order, key=reranked.get, reverse=True)

        meaning_place = {int(i): n for n, i in enumerate(meaning_order, start=1)}
        word_place = {int(i): n for n, i in enumerate(word_order, start=1)}
        return [{**self.passages[i],
                 "position": i,
                 "similarity": float(by_meaning[i]),
                 "meaning_place": meaning_place.get(i),
                 "word_place": word_place.get(i),
                 "rerank_score": reranked.get(i)} for i in order[:top]]

    @property
    def small(self):
        return len(self.passages) <= SMALL

    def for_answer(self, question):
        """
        The best five passages, or all of them in reading order for a short document.
        "List all the projects" needs the whole page, and no five passages can be enough for it.
        """
        if not self.small:
            return self.search(question)
        return sorted(self.search(question, top=SMALL), key=lambda p: p["position"])
