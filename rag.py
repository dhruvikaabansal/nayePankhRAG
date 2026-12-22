"""
The retrieval and answering pipeline, with no Streamlit in it, so the app and
evaluate.py run exactly the same code.
"""
import glob
import os

import numpy as np

# Groq retires models regularly. If answers start failing with a model error,
# check https://console.groq.com/docs/deprecations and set GROQ_MODEL.
DEFAULT_MODEL = "openai/gpt-oss-20b"
# Only stops questions that have nothing to do with the documents. Similarity
# cannot do more than that: "who is the CEO?" scores higher than some questions
# the documents do answer (run evaluate.py to see), so for anything on topic the
# refusal is the LLM's job.
DEFAULT_THRESHOLD = 0.15
REFUSAL = "I couldn't find that in NayePankh's information."


def load_and_chunk_documents(folder="."):
    """Load text documents from folder and chunk by paragraph."""
    docs = []
    # Find all txt files matching 0*.txt
    files = glob.glob(os.path.join(folder, "0*.txt"))
    files = sorted(files)

    for file_path in files:
        filename = os.path.basename(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if not lines:
            continue

        # Parse first line for real/synthetic metadata
        source_line = lines[0].strip()
        is_synthetic = "SYNTHETIC" in source_line

        # Skip technical metadata header
        start_idx = 1
        while start_idx < len(lines) and not lines[start_idx].strip():
            start_idx += 1

        content = "".join(lines[start_idx:]).strip()

        # Split by paragraph (double newline)
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

        # The first paragraph is the document's title. On its own it matches any
        # question naming NayePankh and answers none of them, so it goes with
        # every chunk as context instead of competing for a retrieval slot.
        title, paragraphs = paragraphs[0], paragraphs[1:]

        for idx, paragraph in enumerate(paragraphs):
            # If paragraph is unusually long, chunk it into smaller blocks with sentence boundaries
            if len(paragraph) > 600:
                sentences = paragraph.split(". ")
                sub_chunk = ""
                for s in sentences:
                    s_clean = s.strip()
                    if not s_clean:
                        continue
                    if not s_clean.endswith("."):
                        s_clean += "."

                    if len(sub_chunk) + len(s_clean) < 500:
                        sub_chunk += (" " if sub_chunk else "") + s_clean
                    else:
                        docs.append({
                            "text": sub_chunk.strip(),
                            "title": title,
                            "source_file": filename,
                            "is_synthetic": is_synthetic,
                            "chunk_id": f"{filename}_chunk_{idx}_p1"
                        })
                        sub_chunk = s_clean
                if sub_chunk:
                    docs.append({
                        "text": sub_chunk.strip(),
                        "title": title,
                        "source_file": filename,
                        "is_synthetic": is_synthetic,
                        "chunk_id": f"{filename}_chunk_{idx}_p2"
                    })
            else:
                docs.append({
                    "text": paragraph,
                    "title": title,
                    "source_file": filename,
                    "is_synthetic": is_synthetic,
                    "chunk_id": f"{filename}_chunk_{idx}"
                })
    return docs


def text_to_embed(doc):
    return f"{doc['title']}\n{doc['text']}"


def compute_cosine_similarity(query_vector, doc_vectors):
    """Numpy cosine similarity computation."""
    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return np.zeros(doc_vectors.shape[0])
    doc_norms = np.linalg.norm(doc_vectors, axis=1)
    doc_norms = np.where(doc_norms == 0, 1e-10, doc_norms)
    dot_products = np.dot(doc_vectors, query_vector)
    return dot_products / (query_norm * doc_norms)


def retrieve_top_k_union(encode, current_query, chat_history, docs, doc_embeddings,
                         k_current=6, k_combined=3, threshold=DEFAULT_THRESHOLD):
    """Retrieve top chunks for both current query and history-combined query, and return their union."""
    # 1. Retrieve for current query
    curr_vector = encode([current_query])[0]
    curr_sims = compute_cosine_similarity(curr_vector, doc_embeddings)
    curr_indices = np.argsort(curr_sims)[::-1][:k_current]

    # Check relevance of current query
    best_curr_sim = curr_sims[curr_indices[0]] if len(curr_indices) > 0 else 0.0

    # 2. Retrieve for combined query (if history exists)
    user_messages = [msg["content"] for msg in chat_history if msg["role"] == "user"]
    combined_indices = []
    best_combined_sim = 0.0
    combined_sims = None

    if len(user_messages) > 1:
        # Combined query helps resolve implicit references ("that benefit", "how do I join it")
        combined_query = f"{user_messages[-2]} {current_query}"
        comb_vector = encode([combined_query])[0]
        combined_sims = compute_cosine_similarity(comb_vector, doc_embeddings)
        combined_indices = np.argsort(combined_sims)[::-1][:k_combined]
        best_combined_sim = combined_sims[combined_indices[0]] if len(combined_indices) > 0 else 0.0

    # Check overall relevance (best of current or combined query)
    best_sim = max(best_curr_sim, best_combined_sim)
    is_relevant = best_sim >= threshold

    # Merge retrieved indices while preserving uniqueness
    retrieved_dict = {}

    # Add current query results
    for idx in curr_indices:
        sim = float(curr_sims[idx])
        retrieved_dict[idx] = {
            "doc": docs[idx],
            "similarity": sim
        }

    # Add combined query results (overwriting similarity only if it's higher)
    for idx in combined_indices:
        sim = float(combined_sims[idx])
        if idx in retrieved_dict:
            retrieved_dict[idx]["similarity"] = max(retrieved_dict[idx]["similarity"], sim)
        else:
            retrieved_dict[idx] = {
                "doc": docs[idx],
                "similarity": sim
            }

    # Sort merged results by similarity score
    merged_results = sorted(retrieved_dict.values(), key=lambda x: x["similarity"], reverse=True)

    return merged_results, is_relevant


SYSTEM_PROMPT = """You are a demo assistant that answers questions about NayePankh Foundation, a youth-led Indian NGO (12A/80G registered).

You must answer the user's question based ONLY on the retrieved context chunks provided below.
Do not use any external knowledge or make assumptions outside the provided text.
If the context does not contain the answer, reply exactly: "I couldn't find that in NayePankh's information."

Retrieved Context Chunks:
{context}

Guidelines:
1. Provide a direct, helpful, and concise answer.
2. Stick strictly to the facts in the context. Do not invent any numbers, places, or dates.
3. Do not mention "context", "document", "retrieved chunks" or "based on the provided context" in your answer to the user. You are not an official NayePankh channel: never claim to be, and never promise anything on its behalf.
"""


def generate_answer(client, question, history, retrieved, model=None):
    """Ask the LLM to answer from the retrieved chunks. Returns (answer, refused)."""
    context = "\n\n".join(
        f"Source: {item['doc']['title']}\n{item['doc']['text']}" for item in retrieved
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    # Only the last 3 turns, to stay inside the rate limit.
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    messages.append({"role": "user", "content": question})

    completion = client.chat.completions.create(
        model=model or os.environ.get("GROQ_MODEL") or DEFAULT_MODEL,
        messages=messages,
        temperature=0.0,
        # These models think before answering and the thinking counts towards
        # the limit, so a tight limit can come back as an empty answer.
        max_completion_tokens=1500,
        reasoning_effort="low",
    )
    answer = (completion.choices[0].message.content or "").strip()
    # Models often return a typographic apostrophe, which would slip past an
    # exact comparison and show a refusal with citations attached.
    if not answer or REFUSAL.rstrip(".") in answer.replace("\u2019", "'"):
        return REFUSAL, True
    return answer, False
