import numpy as np

from search import Searcher, WordIndex, fuse, words

PASSAGES = [
    {"title": "Donations", "text": "Money can be returned within seven days."},
    {"title": "Contact", "text": "Call 8318500748 between nine and five."},
    {"title": "Volunteers", "text": "No experience is needed to join."},
]


def encode(texts):
    """A stand-in for the real model: it knows that 'refund' means returned money, and nothing else."""
    topics = (("refund", "returned", "money"), ("experience", "join"))
    return np.array([[sum(w in t.lower() for w in topic) for topic in topics] + [0.1] for t in texts])


def titles(results):
    return [r["title"] for r in results]


def test_words_ignores_case_commas_and_plurals():
    assert words("The 4,000 Schools") == ["4000", "school"]


def test_rare_words_count_for_more():
    index = WordIndex(["drive drive report", "drive okhla", "drive delhi"])
    assert index.scores("drive okhla").argmax() == 1


def test_a_word_no_passage_has_scores_zero():
    assert WordIndex(["one", "two"]).scores("zebra").tolist() == [0, 0]


def test_fusion_prefers_what_both_lists_like():
    assert fuse([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_meaning_finds_a_synonym_that_words_cannot():
    searcher = Searcher(PASSAGES, encode)
    assert titles(searcher.search("refund?", mode="meaning"))[0] == "Donations"
    assert searcher.search("refund?", mode="words") == []


def test_words_find_a_number_that_meaning_cannot():
    searcher = Searcher(PASSAGES, encode)
    assert titles(searcher.search("8318500748", mode="words")) == ["Contact"]
    assert titles(searcher.search("whose number is 8318500748"))[0] == "Contact"


def test_the_reranker_has_the_last_word():
    def rerank(question, texts):
        return [1.0 if "Volunteers" in t else 0.0 for t in texts]

    results = Searcher(PASSAGES, encode, rerank).search("refund?")
    assert titles(results)[0] == "Volunteers"
    assert results[0]["rerank_score"] == 1.0


def test_top_limits_the_results():
    assert len(Searcher(PASSAGES, encode).search("money", top=2)) == 2


def test_a_short_document_is_read_whole_and_in_order():
    index = Searcher([{"title": "Resume", "text": f"Project {n}"} for n in range(7)], encode,
                     rerank=lambda q, texts: np.arange(len(texts)))
    assert index.small
    assert [p["position"] for p in index.for_answer("list all the projects")] == list(range(7))


def test_a_long_document_still_gives_the_best_five():
    index = Searcher([{"title": "Book", "text": f"Page {n}"} for n in range(40)], encode)
    assert not index.small and len(index.for_answer("page")) == 5
