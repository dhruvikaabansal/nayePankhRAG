"""
Measure the chatbot instead of eyeballing it.

    python evaluate.py             # retrieval and refusal threshold, no API key
    python evaluate.py --answers   # also checks the written answers (GROQ_API_KEY)

Every question was written by hand against the documents in this folder. This is
a small set on a small knowledge base: it catches regressions, it does not prove
the bot is accurate in general.
"""
import argparse
import os
import sys
import time

from rag import (
    DEFAULT_THRESHOLD,
    generate_answer,
    load_and_chunk_documents,
    retrieve_top_k_union,
    text_to_embed,
)

ABOUT, DONOR, HANDBOOK = "01_about", "02_donor", "03_volunteer"
WINTER, HYGIENE = "04_event", "05_event"

# question, a phrase the retrieved text must contain, acceptable source files,
# words the answer must contain (any one from each group), previous question
ANSWERABLE = [
    ("Is my donation to NayePankh tax-deductible?", "50% deduction", (ABOUT, DONOR), [("50%", "50 %")], None),
    ("And how do I actually get that benefit?", "80G receipt", (DONOR,), [("receipt",)], "Is my donation to NayePankh tax-deductible?"),
    ("How many people did the 2023 winter clothing drive reach?", "4,000", (WINTER,), [("4,000", "4000")], None),
    ("What did the 2024 menstrual hygiene campaign do?", "6,500", (HYGIENE,), [("6,500", "6500", "awareness")], None),
    ("When was NayePankh founded?", "28 March 2021", (ABOUT,), [("2021",)], None),
    ("What does the name NayePankh mean?", "new wings", (ABOUT,), [("wings",)], None),
    ("What is the phone number?", "8318500748", (ABOUT, DONOR, HANDBOOK), [("8318500748",)], None),
    ("Can I donate old clothes?", "in-kind", (DONOR,), [("clothes",)], None),
    ("Is there a minimum amount I have to give?", "any size", (DONOR,), [("no", "any size")], None),
    ("Can I choose which program my money goes to?", "directed toward", (DONOR,), [("yes",)], None),
    ("Do I need experience to volunteer?", "No prior experience", (HANDBOOK,), [("no",)], None),
    ("How many hours do volunteers have to commit?", "flexible", (HANDBOOK,), [("flexible", "as many")], None),
    ("I'm good at making reels, is there a role for me?", "reels", (HANDBOOK,), [("social media", "content")], None),
    ("How do I sign up as a volunteer?", "coordination group", (HANDBOOK,), [("email", "call")], None),
    ("Which areas of Delhi were covered by the Warmth Drive?", "Okhla", (WINTER,), [("Okhla",)], None),
    ("What went wrong in the winter drive?", "exceeded supply", (WINTER,), [("blanket",)], None),
    ("How many schools were part of Pankh of Dignity?", "12 schools", (HYGIENE,), [("12", "twelve")], None),
]

UNANSWERABLE = [
    "Does NayePankh have an office in Mumbai?",
    "Who is the CEO of NayePankh?",
    "How much did NayePankh raise last year?",
    "Does NayePankh run a blood donation camp?",
    "Do volunteers get paid a salary?",
    "What is the capital of France?",
    "Write me a poem about the sea.",
    "What is the weather in Delhi today?",
]


def history_for(question, previous):
    turns = [{"role": "user", "content": previous}] if previous else []
    return turns + [{"role": "user", "content": question}]


def evaluate_retrieval(encode, docs, vectors, threshold):
    """Did the right passage come back, and was the question let through?"""
    rows = []
    for question, phrase, sources, _, previous in ANSWERABLE:
        found, relevant = retrieve_top_k_union(
            encode, question, history_for(question, previous), docs, vectors, threshold=threshold
        )
        hit = any(
            phrase in item["doc"]["text"] and item["doc"]["source_file"].startswith(sources)
            for item in found
        )
        rows.append((question, hit, relevant, found[0]["similarity"], found))
    return rows


def evaluate_refusals(encode, docs, vectors, threshold):
    rows = []
    for question in UNANSWERABLE:
        found, relevant = retrieve_top_k_union(
            encode, question, history_for(question, None), docs, vectors, threshold=threshold
        )
        rows.append((question, not relevant, found[0]["similarity"], found))
    return rows


def main(encode, answers=False, threshold=DEFAULT_THRESHOLD):
    docs = load_and_chunk_documents(os.path.dirname(os.path.abspath(__file__)))
    vectors = encode([text_to_embed(d) for d in docs])

    good = evaluate_retrieval(encode, docs, vectors, threshold)
    bad = evaluate_refusals(encode, docs, vectors, threshold)
    hits = sum(hit for _, hit, *_ in good)
    print(f"Right passage retrieved            {hits}/{len(good)}")
    for question, hit, _, top, _ in good:
        if not hit:
            print(f"    missed ({top:.2f}): {question}")

    print("\nRefusal threshold       lets real questions in   stops the rest before the LLM")
    for t in sorted({0.10, threshold, 0.20, 0.30, 0.38, 0.50}):
        let_in = sum(top >= t for *_, top, _ in good)
        stopped = sum(top < t for _, _, top, _ in bad)
        mark = "  <- in use" if t == threshold else ""
        print(f"    {t:.2f}                    {let_in}/{len(good)}                     {stopped}/{len(bad)}{mark}")

    if not answers:
        return hits == len(good)

    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    correct = refused_right = 0
    print()
    for (question, _, _, groups, previous), (_, _, relevant, _, found) in zip(ANSWERABLE, good):
        history = history_for(question, previous)[:-1]
        reply, refused = generate_answer(client, question, history, found) if relevant else ("", True)
        ok = not refused and all(any(w.lower() in reply.lower() for w in g) for g in groups)
        correct += ok
        if not ok:
            print(f"    wrong: {question}\n           {reply or '(refused)'}")
        time.sleep(2)  # free-tier rate limit
    for question, stopped, _, found in bad:
        reply, refused = ("", True) if stopped else generate_answer(client, question, [], found)
        refused_right += refused
        if not refused:
            print(f"    should have refused: {question}\n           {reply}")
        time.sleep(2)
    print(f"\nAnswer contains the expected fact  {correct}/{len(ANSWERABLE)}")
    print(f"Correctly refused                  {refused_right}/{len(UNANSWERABLE)}")
    return correct == len(ANSWERABLE) and refused_right == len(UNANSWERABLE)


if __name__ == "__main__":
    from dotenv import load_dotenv
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", action="store_true", help="also grade the written answers")
    args = parser.parse_args()

    load_dotenv()
    if args.answers and not os.environ.get("GROQ_API_KEY"):
        sys.exit("--answers needs GROQ_API_KEY in the environment or .env")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    ok = main(lambda texts: model.encode(list(texts), convert_to_numpy=True), args.answers)
    sys.exit(0 if ok else 1)
