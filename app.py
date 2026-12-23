"""The chat page. Run with: streamlit run app.py"""
import hashlib
import os
from datetime import date

import streamlit as st
from dotenv import load_dotenv

from answer import BACKUP_MODEL, answer, standalone_question
from documents import load_upload, load_website
from models import load_encoder, load_english, load_reranker
from search import Searcher
from spelling import Speller

load_dotenv()
st.set_page_config(page_title="Ask the documents", page_icon="📄", initial_sidebar_state="expanded")

EXAMPLES = {
    "If I give 10,000 rupees, how much tax do I save?": "Numbers, checked against the page",
    "What do I get from an internship here?": "An answer from several passages",
    "Who started NayePankh, and when?": "Try a follow-up after this: what did they do before that?",
    "Does NayePankh have an office in Mumbai?": "Not on the website, so it should refuse",
}


@st.cache_resource(show_spinner="Loading the search models (a few seconds the first time)...")
def models():
    return load_encoder(), load_reranker()


@st.cache_data(show_spinner="Reading the documents...", max_entries=5)
def embeddings(key, _passages):
    """The slow part of reading, done once for each set of documents. The key is a hash of their contents."""
    encode, _ = models()
    return encode([Searcher.full_text(p) for p in _passages])


@st.cache_resource(show_spinner=False)
def english():
    return load_english()


def searcher(key, passages):
    """
    Built fresh for each question, which takes milliseconds. A cached Searcher outlives
    an update to its own code, and then the page calls methods that the old one lacks.
    """
    return Searcher(passages, *models(), vectors=embeddings(key, passages))


def respond(key, passages, question, history):
    """Search and answer. If one model has used up its free limit, the other one is asked."""
    from groq import Groq, RateLimitError

    question = Speller([Searcher.full_text(p) for p in passages], english()).fix(question)
    client = Groq(api_key=api_key(), max_retries=1)
    for model in (None, BACKUP_MODEL):
        try:
            searched = standalone_question(client, question, history, model)
            index = searcher(key, passages)
            found = index.for_answer(searched)
            result = answer(client, searched, found, model, whole=index.small)
            return {**result, "searched": searched, "passages": found}
        except RateLimitError:
            if model == BACKUP_MODEL:
                raise


@st.cache_data(show_spinner=False, max_entries=200)
def respond_to_first(key, _passages, question):
    """An opening question always gets the same answer, so repeats cost none of the daily limit."""
    return respond(key, _passages, question, [])


def api_key():
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    try:
        return st.secrets.get("GROQ_API_KEY")
    except FileNotFoundError:
        return None


def where(passage):
    if passage["source"].startswith("https://"):
        return passage["source"].removeprefix("https://")
    return passage["source"] + (f", page {passage['page']}" if passage["page"] else "")


def show(message):
    """One chat message. An answer also shows its sources and how they were found."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if not message.get("passages"):
            return
        for n in message["cited"]:
            passage = message["passages"][n - 1]
            with st.expander(f"[{n}] {where(passage)}"):
                st.text(passage["text"])
                if passage["source"].startswith("https://"):
                    st.link_button("Open the page", passage["source"])
        with st.expander("How this was found"):
            if message["searched"] != message["question"]:
                st.caption(f"Searched for: {message['searched']}")
            if message["problem"]:
                st.caption(f"The check caught a problem in the model's reply: {message['problem']}")
            st.dataframe([{
                "Passage": n,
                "Place by meaning": p["meaning_place"],
                "Place by words": p["word_place"],
                "Reranker score": round(p["rerank_score"], 2),
                "Cited": n in message["cited"],
                "Text": p["text"],
            } for n, p in enumerate(message["passages"], start=1)], hide_index=True)


with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Ask about your own files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    st.caption("Files stay in this app's memory. The passages used for an answer are sent to Groq, "
               "so don't upload anything private.")
    if st.button("Clear chat"):
        st.session_state.messages = []

passages, digest = [], hashlib.sha256()
for file in files:
    digest.update(file.getvalue())
    try:
        found = load_upload(file.name, file)
    except Exception:  # pypdf raises many kinds of error on a damaged file
        found = []
    if not found:
        st.sidebar.warning(f"No text found in {file.name}. A scanned PDF needs text recognition first.")
    passages += found
own_files = bool(passages)
if not own_files:
    passages, read_on = load_website()
    digest = hashlib.sha256("".join(p["text"] for p in passages).encode())
key = digest.hexdigest()

# A different set of documents starts a new conversation.
if st.session_state.get("documents") != key:
    st.session_state.documents = key
    st.session_state.messages = []

st.title("Ask the documents")
if own_files:
    st.write(f"Answers come only from your files ({len(passages)} passages), with sources you can open.")
else:
    st.write(f"Questions about NayePankh Foundation, an Indian NGO, answered from its website as it was on "
             f"{date.fromisoformat(read_on):%d %B %Y}. "
             "This is a student project, not an official service. You can also add your own files in the sidebar.")

for message in st.session_state.messages:
    show(message)

question = st.chat_input("Ask a question")
if not own_files and not st.session_state.messages and not question:
    for text, why in EXAMPLES.items():
        if st.button(text, help=why):
            question = text

if question:
    from groq import GroqError

    history = list(st.session_state.messages)
    show({"role": "user", "content": question})
    st.session_state.messages.append({"role": "user", "content": question})
    if not api_key():
        st.error("Add GROQ_API_KEY to the .env file or to the app's secrets, then reload.")
        st.stop()
    try:
        with st.spinner("Searching and writing..."):
            if history:
                result = respond(key, passages, question, history)
            else:
                result = respond_to_first(key, passages, question)
    except GroqError as error:
        st.session_state.messages.pop()
        print(f"Groq call failed: {error}")
        st.error("The language model did not answer. It may be at its free limit, so try again later.")
        st.stop()
    st.session_state.messages.append({
        "role": "assistant", "content": result["text"], "cited": result["cited"], "problem": result["problem"],
        "question": question, "searched": result["searched"], "passages": result["passages"]})
    st.rerun()
