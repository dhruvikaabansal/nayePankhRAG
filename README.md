# Ask the documents

**[Try it live](https://dhruvika-document-chat.streamlit.app)** (if it is asleep, press the button to wake it)

[![CI](https://github.com/dhruvikaabansal/nayePankhRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/dhruvikaabansal/nayePankhRAG/actions/workflows/ci.yml)

A chatbot that answers only from the documents you give it, shows where each answer came from, and says so when the
answer is not there. It comes loaded with 22 pages from the website of
[NayePankh Foundation](https://nayepankh.com), an Indian NGO, and it also takes your own PDF and text files.

This is a student project, not an official NayePankh service.

## Does the search work?

Each question has one right passage. The first table uses [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), a
public question set about Wikipedia articles that nobody wrote with this project in mind: 1,000 random questions over
1,204 passages.

| Search | Right passage first | In the top 5 |
| :--- | ---: | ---: |
| Meaning only (the first version of this project) | 66.2% | 89.7% |
| Words only | 80.0% | 94.5% |
| Both, merged | 77.0% | 96.0% |
| **Both, then reranker (used now)** | **90.3%** | **98.3%** |

The same comparison on 40 questions I wrote about the NayePankh website, over 128 passages:

| Search | Right passage first | In the top 5 |
| :--- | ---: | ---: |
| Meaning only | 65.0% | 95.0% |
| Words only | 67.5% | 92.5% |
| Both, merged | 80.0% | 97.5% |
| **Both, then reranker (used now)** | **95.0%** | **100.0%** |

Merging alone was worse than words alone at putting the right passage first on SQuAD, whose questions reuse words from
the text. Its value is a better shortlist for the reranker. No setting was tuned on either set.

## How it works

```
question
   │  misspelled words are fixed, and a follow-up like "how do I get that?" is first rewritten to stand alone
   ▼
search by meaning (MiniLM embeddings)  +  search by words (BM25)
   │  the two rankings are merged by reciprocal rank fusion
   ▼
reranker reads the question with each of the top 20 passages and keeps the best 5
   ▼
Groq model writes an answer that cites passages, or refuses
   ▼
plain code checks the citations and the numbers   →   one retry   →   otherwise withheld
```

| File | What it does |
| :--- | :--- |
| `website.py` | Reads the NGO's pages and saves them as passages |
| `documents.py` | Cuts pages and uploaded files into short passages |
| `spelling.py` | Fixes misspelled words in the question |
| `search.py` | Both searches, the merge and the reranking |
| `answer.py` | The prompts, and the check on every answer |
| `evaluate.py` | All the numbers on this page |
| `app.py` | The chat page |

## Decisions worth explaining

**Two searches, because they fail differently.** Search by meaning finds "ashamed to take food" when the page says
"queues that shame". It is weak on names and codes, which search by words gets exactly right. Their scores are on
different scales, so the merge uses only each passage's place in the two lists.

**A reranker, but only on 20 passages.** The embedding model reads the question and the passage separately. The
reranker reads them together, which is more accurate and far too slow to run on everything.

**Spelling is fixed in code, and carefully.** "Can a student intern hered" was refused, while "here" was answered. A
word is changed only if it is not an English word and is one slip (two in a long word) from a word in the documents.
The page then shows what it searched for. With one random slip in each of the 40 website questions, three times over,
the right passage came first 88.3% of the time as typed and 92.5% after fixing. No correctly spelled question was
changed. A slip that makes another real word, like "form" for "from", is not caught, and a rare word can be misread.

**A short document is read whole.** "List all the projects" on a one-page resume found only one of them, because no
five passages held them all. Up to 12 passages, about three pages, now go to the model together and in reading order.
Longer documents still use the best five, so a question that needs all of a long document can miss parts.

**Code checks the answer, not just the prompt.** A prompt is a request. `check()` in `answer.py` rejects an answer that
cites nothing, cites a passage that does not exist, or contains a number that its cited passages do not. The model
gets one more try, told what was wrong. After that the answer is withheld. This does not catch a wrong claim made
only of words.

**No vector database.** The vectors fit in memory and a search takes milliseconds. A database would earn its place
with far more documents or several servers.

**BM25 is written out here** instead of imported. It is about 30 lines, and it is the part of the search people most
often treat as a black box.

## Are the answers right?

One run with `openai/gpt-oss-20b` on the questions about the NayePankh website. Every reply was also read by hand.

| Questions | Result |
| :--- | :--- |
| 40 that the website answers | 37 answered correctly, 3 refused, 0 answered wrongly |
| 15 that it does not answer | 15 refused |

The three wrong refusals say more than the total:

- The number check blocked "Covid-19", because the page says "Covid 2020". Numbers inside a name are now ignored. The
  run above is from before that fix.
- It also blocked "2031", worked out from "renewed in 2026 for 5 years". That is the cost of a check that accepts only
  numbers it can see, and I would rather have a refusal than a wrong date.
- The model refused "Can I use my father's PAN?", although the page says whose PAN to use.

A test on SQuAD questions is unfinished. 25 of 100 ran before the free limit was reached, which is too few to report,
and none of them were the questions that should be refused.

## Run it

You need Python 3.10 or newer and a free key from [console.groq.com](https://console.groq.com).

```bash
pip install -r requirements.txt
echo "GROQ_API_KEY=your-key" > .env
streamlit run app.py
```

The two search models (about 180 MB, run with ONNX Runtime) download on the first run and then work offline. Only the question, recent chat
and the passages used for an answer are sent to Groq.

```bash
python evaluate.py website               # search only, no key needed
python evaluate.py website --typos       # the same questions, misspelled
python evaluate.py squad                 # the SQuAD table, about 20 minutes on a laptop CPU
python evaluate.py squad --answers 100   # writes and grades real answers, and carries on if stopped
pip install -r requirements-dev.txt && pytest
```

## Limits

- The website was read on the date shown in the app. Run `python website.py` to refresh it.
- Bank details are left out on purpose. Nobody should send money on a demo's word.
- Scanned PDFs have no text to read, so they need text recognition first.
- Groq's free tier can allow as few as 100 requests a day for a model, and a follow-up question uses two. The app
  moves to a second model when the first runs out, and does not ask again for an opening question it has answered.
- It has been measured in English only.
- The reranker takes 0.3 to 1 second per question on a CPU.
