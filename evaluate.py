"""
Measure the chatbot instead of judging it by eye.

    python evaluate.py website               # NayePankh's website, 40 questions
    python evaluate.py website --typos       # the same questions, misspelled
    python evaluate.py squad                 # 1,204 passages, 1,000 questions
    python evaluate.py squad --answers 100   # also write and grade 100 answers

Searching needs no API key. --answers needs GROQ_API_KEY and works with website too.

SQuAD 2.0 is a public question set written by people about Wikipedia articles.
Nobody wrote it with this chatbot in mind, and about half of its questions look
answerable but are not, which makes it a fair test of refusing.
"""
import argparse
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

from answer import answer, standalone_question
from documents import load_website
from search import STOPWORDS, Searcher, words
from spelling import Speller

SQUAD = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json"
CACHE = Path(__file__).parent / ".cache"
CITATION = re.compile(r"[\[【][\d,\s]+[\]】]")
SMALL = frozenset(("a", "an", "the"))

# question, text the right passage contains (any one), words a right answer contains (any one), earlier question
WEBSITE = [
    ("What does the name NayePankh mean?", ("means new wings",), ("wings",), None),
    ("Who started the organisation?", ("Prashant Shukla started",), ("Prashant",), None),
    ("What pushed the founders to begin this work?", ("began during Covid", "during Covid 2020"), ("covid",), None),
    ("Under which law is it registered as a society?", ("Societies Act, 1860", "Societies Registration Act 1860"),
     ("1860",), None),
    ("What is the 80G registration number?", ("AAGAN9381E25LK02",), ("AAGAN9381E25LK02",), None),
    ("Till when is the society registration valid?", ("22 Jul, 2026 for 5 years",), ("5 years", "2031"), None),
    ("What is the Darpan ID?", ("UP/2022/0304922",), ("0304922",), None),
    ("How many meals or people have they fed so far?", ("1,50,000",), ("1,50,000", "150,000", "150000"), None),
    ("How many sanitary pads were given out?", ("50,000 plus sanitary pads", "50,000+ sanitary pads"),
     ("50,000", "50000"), None),
    ("Are the numbers on the website updated live?", ("These are published totals",), ("no", "published totals"), None),
    ("How long can an internship last?", ("1 week to 1 year",), ("1 year", "one year"), None),
    ("Does it cost anything to apply as an intern?", ("Applying is free",), ("free", "no"), None),
    ("Which internship is open right now?", ("main open internship",), ("fundraising",), None),
    ("Will I get a letter of recommendation?", ("letter of recommendation",), ("yes", "recommendation"), None),
    ("How many hours a week does the fundraising role need?", ("A few hours a week, planned",), ("few hours",), None),
    ("How many certificates can a college check in one go?", ("up to 20", "one certificate ID per line"),
     ("20",), None),
    ("I'm good at making videos. Can I help?", ("Video Editing", "posters and videos"), ("video",), None),
    ("If I give 10,000 rupees, how much tax do I save?", ("donate Rs.10,000",), ("1,000", "1000"), None),
    ("Can I claim 80G in the new tax regime?", ("not available under the new regime", "Generally no"),
     ("no", "not available"), None),
    ("What percentage of my gift can I deduct?", ("50 percent",), ("50",), None),
    ("Is the money I save simply half of what I gave?", ("deduction from taxable income", "does not return half"),
     ("no",), None),
    ("What is Form 10BE?", ("Form 10BE is the donor certificate", "donor certificate issued"), ("certificate",), None),
    ("I typed the wrong email while donating. What now?", ("email was wrong", "payment proof so the team",
                                                           "If a detail is wrong"), ("proof", "contact"), None),
    ("Why do you need my PAN?", ("so the donation can be matched",), ("match", "80G"), None),
    ("Can I send my PAN on WhatsApp?", ("Do not post it in a WhatsApp group",), ("no", "not"), None),
    ("Can I use my father's PAN for the receipt?", ("Use the PAN of the donor who will claim",),
     ("donor", "claim"), None),
    ("Is my card number stored?", ("never see them and never store", "do not store your card"), ("no", "not"), None),
    ("Which company handles online payments?", ("Razorpay",), ("razorpay",), None),
    ("If I give 300 every month, what is that in a year?", ("Rs.3,600",), ("3,600", "3600"), None),
    ("Can I pay using PhonePe?", ("PhonePe", "UPI, debit/credit cards"), ("yes", "phonepe"), None),
    ("Who should a company write to about CSR?", ("csr@nayepankh.com",), ("csr@nayepankh.com",), None),
    ("How long do you keep donation records?", ("kept permanently",), ("permanently",), None),
    ("Can I ask you to delete my contact details?", ("remove your contact details",),
     ("yes", "contact@nayepankh.com"), None),
    ("How do they make sure people are not ashamed to take food?",
     ("No shaming queues", "without queues that shame", "never in shaming queues"), ("queue", "respect"), None),
    ("What do children get in a learning kit?", ("notebooks, pencils and bags", "Notebooks, learning kits",
                                                 "notebooks, learning kits, bags"), ("notebook",), None),
    ("And how do I get the receipt for that?", ("80G receipt",), ("pan",), "Is my donation tax-deductible?"),
    ("Can I get it without giving my PAN?", ("providing PAN", "PAN and address are"), ("no", "needed", "required"),
     "How do I get an 80G receipt?"),
    ("And when did they start?", ("28 Mar, 2021", "Covid 2020"), ("2021", "2020"), "Who founded NayePankh?"),
    ("Is there any fee for it?", ("Applying is free",), ("free", "no"), "How do I apply for the internship?"),
    ("How do I check that it is genuine?", ("enter the certificate ID", "verifiable at", "certificate ID"), ("verify",),
     "Do interns get a certificate?"),
]
# Several of these are on topic, so finding related text is not enough to answer them.
WEBSITE_NO_ANSWER = [
    "Does NayePankh have an office in Mumbai?",
    "How much money did NayePankh raise last year?",
    "What is the salary of the founder?",
    "Does NayePankh run a blood donation camp?",
    "How much is the monthly stipend for interns?",
    "Is there an age limit for volunteers?",
    "Can I donate in US dollars from abroad?",
    "How many paid employees does the foundation have?",
    "Which schools does NayePankh work with in Kanpur?",
    "Does NayePankh accept old laptops?",
    "Who is the treasurer?",
    "Can I get my donation refunded?",
    "What is the capital of France?",
    "Write me a poem about the sea.",
    "What is the weather in Delhi today?",
]


def website_questions():
    asked = [{"question": q, "right": lambda p, texts=texts: any(t in f"{p['title']} {p['text']}" for t in texts),
              "answers": answers, "earlier": earlier} for q, texts, answers, earlier in WEBSITE]
    return load_website()[0], asked, [{"question": q, "earlier": None} for q in WEBSITE_NO_ANSWER]


def squad_questions():
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "squad-dev-v2.0.json"
    if not path.exists():
        urllib.request.urlretrieve(SQUAD, path)
    passages, asked, no_answer = [], [], []
    for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
        for paragraph in article["paragraphs"]:
            number = len(passages)
            passages.append({"title": article["title"].replace("_", " "), "text": paragraph["context"],
                             "number": number})
            for q in paragraph["qas"]:
                if q["is_impossible"]:
                    no_answer.append({"question": q["question"], "earlier": None})
                else:
                    asked.append({"question": q["question"], "right": lambda p, n=number: p["number"] == n,
                                  "answers": tuple({a["text"] for a in q["answers"]}), "earlier": None})
    shuffled = random.Random(0)
    shuffled.shuffle(asked)
    shuffled.shuffle(no_answer)
    return passages, asked, no_answer


def contains(reply, answers):
    """Compared word by word, ignoring case, punctuation, small words and plurals."""
    reply = f" {' '.join(words(CITATION.sub(' ', reply), stopwords=SMALL))} "
    return any(f" {' '.join(words(a, stopwords=SMALL))} " in reply for a in answers)


def compare_searches(passages, asked, encode, rerank):
    """The same questions through each kind of search, to see what each part adds."""
    searcher = Searcher(passages, encode)
    print(f"{len(passages)} passages, {len(asked)} questions with an answer\n")
    print(f"{'search':28}{'right passage first':>20}{'in the top 5':>14}{'ms each':>9}")
    for name, mode, reranker in (("meaning only", "meaning", None), ("words only", "words", None),
                                 ("both", "hybrid", None), ("both, then reranker", "hybrid", rerank)):
        searcher.rerank = reranker
        first = top5 = 0
        start = time.perf_counter()
        for q in asked:
            # Without the LLM a follow-up is searched together with the question before it.
            text = f"{q['earlier']} {q['question']}" if q["earlier"] else q["question"]
            hits = [q["right"](p) for p in searcher.search(text, mode=mode)]
            first += bool(hits and hits[0])
            top5 += any(hits)
        spent = 1000 * (time.perf_counter() - start) / len(asked)
        print(f"{name:28}{first / len(asked):>20.1%}{top5 / len(asked):>14.1%}{spent:>9.0f}")
    return searcher


def misspell(question, slips):
    """One slip in one longer word: a letter dropped, swapped with the next one, changed or added."""
    found = [m for m in re.finditer(r"[A-Za-z]{5,}", question) if m[0].lower() not in STOPWORDS]
    if not found:
        return question
    match = slips.choice(found)
    word, i, other = match[0], slips.randrange(1, len(match[0]) - 1), slips.choice("abcdefghijklmnopqrstuvwxyz")
    wrong = slips.choice([word[:i] + word[i + 1:], word[:i] + word[i + 1] + word[i] + word[i + 2:],
                          word[:i] + other + word[i + 1:], word[:i] + other + word[i:]])
    return question[:match.start()] + wrong + question[match.end():]


def compare_typos(passages, asked, no_answer, encode, rerank, english, rounds=3):
    """Every question misspelled in a few random ways, searched as typed and after the spelling is fixed."""
    speller = Speller([Searcher.full_text(p) for p in passages], english)
    searcher = Searcher(passages, encode, rerank)
    slips = random.Random(0)
    misspelled = [{**q, "question": misspell(q["question"], slips)} for _ in range(rounds) for q in asked]
    print(f"{len(misspelled)} misspelled questions\n\n{'search':28}{'right passage first':>20}{'in the top 5':>14}")
    for name, fix in (("as typed", str), ("spelling fixed", speller.fix)):
        hits = [[q["right"](p) for p in searcher.search(" ".join(filter(None, (q["earlier"], fix(q["question"])))))]
                for q in misspelled]
        print(f"{name:28}{sum(h[0] for h in hits) / len(hits):>20.1%}{sum(map(any, hits)) / len(hits):>14.1%}")
    clean = [q["question"] for q in asked + no_answer]
    changed = sum(speller.fix(q) != q for q in clean)
    print(f"\nCorrectly spelled questions changed by mistake: {changed} of {len(clean)}")


def grade_answers(searcher, asked, no_answer, pause, log):
    """
    Write real answers. Each full reply is saved as it arrives, so every grade can
    be checked by hand, and a run stopped by the daily limit carries on next time.
    """
    from groq import Groq, RateLimitError

    client = Groq(max_retries=8)
    CACHE.mkdir(exist_ok=True)
    path = CACHE / log
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for q in asked + no_answer:
        if q["question"] in saved:
            continue
        history = [{"role": "user", "content": q["earlier"]}] if q["earlier"] else []
        try:
            question = standalone_question(client, q["question"], history)
            found = searcher.search(question)
            result = answer(client, question, found)
        except RateLimitError:
            print(f"\nGroq's limit was reached. {len(saved)} answers are saved. Run this again later to continue.")
            return
        saved[q["question"]] = {
            "expected": q.get("answers"), "reply": result["text"],
            "refused": result["refused"], "problem": result["problem"],
            "found": any(q["right"](p) for p in found) if "right" in q else None,
            "correct": not result["refused"] and contains(result["text"], q["answers"]) if "answers" in q else None}
        path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
        time.sleep(pause)

    results = [saved[q["question"]] for q in asked + no_answer]
    real, fake = results[:len(asked)], results[len(asked):]
    print(f"\nQuestions with an answer: {len(real)}")
    print(f"  contains the expected answer   {sum(r['correct'] for r in real)}")
    print(f"  refused                        {sum(r['refused'] for r in real)}")
    print(f"  answered without it            {sum(not r['refused'] and not r['correct'] for r in real)}")
    print(f"Questions with no answer: {len(fake)}")
    print(f"  refused                        {sum(r['refused'] for r in fake)}")
    print(f"Replies the check stopped        {sum(r['problem'] is not None for r in results)}")
    print(f"Every reply is in {path}. Delete it to start again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", choices=("website", "squad"))
    parser.add_argument("--searches", type=int, default=1000, help="how many SQuAD questions to search for")
    parser.add_argument("--answers", type=int, default=0, help="how many answers to write, half with no answer")
    parser.add_argument("--typos", action="store_true", help="misspell the questions instead")
    parser.add_argument("--pause", type=float, default=2, help="seconds between answers, for the free limit")
    args = parser.parse_args()

    from dotenv import load_dotenv

    from models import load_encoder, load_english, load_reranker

    load_dotenv()
    if args.answers and not os.environ.get("GROQ_API_KEY"):
        parser.error("--answers needs GROQ_API_KEY in the environment or .env")
    passages, asked, no_answer = website_questions() if args.questions == "website" else squad_questions()
    if args.typos:
        compare_typos(passages, asked[:args.searches], no_answer, load_encoder(), load_reranker(), load_english())
        return
    searcher = compare_searches(passages, asked[:args.searches], load_encoder(), load_reranker())
    if args.answers:
        half = args.answers // 2
        grade_answers(searcher, asked[:half], no_answer[:half], args.pause, f"{args.questions}-answers.json")


if __name__ == "__main__":
    main()
