"""
Fixing misspelled questions before the search.

A word is only changed when it is not an English word, is not in the documents,
and is a slip or two away from a word that the documents use. So a real word
stays as it is, even when it is the wrong one: 'form' is never read as 'from'.
"""
import re
from collections import Counter

from search import STOPWORDS

# Words that take no endings, so "hered" is a slip and not a form of "here".
GRAMMAR = STOPWORDS | set("here also just more most much many some such very only over about after before".split())
ENDINGS = ("s", "es", "ed", "er", "ers", "ing", "ly")


def distance(a, b):
    """How many slips turn a into b: a letter added, dropped, changed, or swapped with its neighbour."""
    before, row = None, list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        before, last, row = row, before, [i]
        for j, y in enumerate(b, start=1):
            slips = min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                slips = min(slips, last[j - 2] + 1)
            row.append(slips)
    return row[-1]


class Speller:
    """
    texts    what the documents say
    english  words that are spelled correctly even if the documents never use them
    """

    def __init__(self, texts, english):
        self.used = Counter(w for t in texts for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2)
        self.known = self.used.keys() | GRAMMAR | set(english)
        self.choices = self.used.keys() | {w for w in GRAMMAR if len(w) > 2}

    def is_word(self, word):
        """'refunded' is not in the list, but 'refund' is, so it must not be read as 'refused'."""
        if word in self.known:
            return True
        stems = [word[:-len(e)] for e in ENDINGS if word.endswith(e)]
        stems += [word[:-1]] * word.endswith(("ed", "er"))  # believed, not foundr
        stems += [stem + "e" for stem in stems] + [word[2:]] * word.startswith(("re", "un"))
        return any(len(stem) > 3 and stem in self.known and stem not in GRAMMAR for stem in stems)

    def fix_word(self, word):
        lower = word.lower()
        if len(lower) < 4 or self.is_word(lower):
            return word
        allowed = 1 if len(lower) < 9 else 2
        near = []
        for choice in self.choices:
            if choice[0] == lower[0] and abs(len(choice) - len(lower)) <= allowed:
                slips = distance(lower, choice)
                if slips <= allowed:
                    near.append((slips, -self.used[choice], choice))
        if not near:
            return word
        best = min(near)[2]
        return best.capitalize() if word[0].isupper() else best

    def fix(self, question):
        # Letters next to a digit, @, dot or slash belong to a code, an email or a web address.
        return re.sub(r"(?<![\w@./'’-])[A-Za-z]+(?![\w@/'’-]|\.\w)", lambda m: self.fix_word(m[0]), question)
