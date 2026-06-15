import os
import glob
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# Load environment variables (.env)
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="NayePankh Foundation - AI Assistant",
    page_icon="🦅",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom styling for branding elements
st.markdown("""
<style>
/* Clean header block styling */
.ngo-header {
    background-color: #ffffff;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 25px;
    border-left: 6px solid #1b4d3e;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.ngo-title {
    color: #1b4d3e;
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0;
}
.ngo-subtitle {
    color: #64748b;
    font-size: 0.95rem;
    margin: 5px 0 0 0;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# RAG PIPELINE FUNCTIONS
# -------------------------------------------------------------

@st.cache_resource
def load_embedding_model():
    """Load the SentenceTransformer model once and cache it."""
    # Runs entirely locally on CPU, no internet required after download
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data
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
                            "source_file": filename,
                            "is_synthetic": is_synthetic,
                            "chunk_id": f"{filename}_chunk_{idx}_p1"
                        })
                        sub_chunk = s_clean
                if sub_chunk:
                    docs.append({
                        "text": sub_chunk.strip(),
                        "source_file": filename,
                        "is_synthetic": is_synthetic,
                        "chunk_id": f"{filename}_chunk_{idx}_p2"
                    })
            else:
                docs.append({
                    "text": paragraph,
                    "source_file": filename,
                    "is_synthetic": is_synthetic,
                    "chunk_id": f"{filename}_chunk_{idx}"
                })
    return docs

@st.cache_data
def get_cached_embeddings(_docs):
    """Compute and cache embeddings for all document chunks."""
    model = load_embedding_model()
    texts = [d["text"] for d in _docs]
    return model.encode(texts, convert_to_numpy=True)

def compute_cosine_similarity(query_vector, doc_vectors):
    """Numpy cosine similarity computation."""
    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return np.zeros(doc_vectors.shape[0])
    doc_norms = np.linalg.norm(doc_vectors, axis=1)
    doc_norms = np.where(doc_norms == 0, 1e-10, doc_norms)
    dot_products = np.dot(doc_vectors, query_vector)
    return dot_products / (query_norm * doc_norms)

def retrieve_top_k_union(current_query, chat_history, docs, doc_embeddings, k_current=3, k_combined=2, threshold=0.38):
    """Retrieve top chunks for both current query and history-combined query, and return their union."""
    model = load_embedding_model()
    
    # 1. Retrieve for current query
    curr_vector = model.encode([current_query], convert_to_numpy=True)[0]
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
        comb_vector = model.encode([combined_query], convert_to_numpy=True)[0]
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

# -------------------------------------------------------------
# APP INITS & DATA LOADING
# -------------------------------------------------------------

# Load documents and compute embeddings
docs = load_and_chunk_documents()
doc_embeddings = get_cached_embeddings(docs)

# Retrieve Groq API key — works locally (.env) and on Streamlit Cloud (st.secrets)
groq_api_key = os.environ.get("GROQ_API_KEY", "")
if not groq_api_key:
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        groq_api_key = ""

# -------------------------------------------------------------
# SIDEBAR / CONFIGURATION
# -------------------------------------------------------------

with st.sidebar:
    # High-quality logo URL from website assets
    st.image("https://assets.zyrosite.com/YKbL494Mv8Ip3qgy/logo-AVLW2LLWZkI8v845.png", width=150)
    st.markdown("### 🦅 NayePankh AI Assistant")
    st.write("This chatbot demonstrates a grounded Retrieval-Augmented Generation (RAG) pipeline.")
    
    st.markdown("---")
    st.write("** NGO Details:**")
    st.write("• Registered 12A & 80G Charity")
    st.write("• Guiding Line: *Badalte Bharat ki Nayi Tasveer*")
    st.write("• Founded: 28 March 2021")
    
    st.markdown("---")
    st.write("**Parameters:**")
    similarity_threshold = st.slider(
        "Refusal Sensitivity Level",
        min_value=0.20,
        max_value=0.60,
        value=0.38,
        step=0.01,
        help="Higher values make refusal more strict. Recommended value: 0.38"
    )
    
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# -------------------------------------------------------------
# MAIN APP INTERFACE
# -------------------------------------------------------------

# Logo-integrated header block
st.markdown("""
<div class="ngo-header">
    <div style="display: flex; align-items: center; gap: 15px;">
        <img src="https://assets.zyrosite.com/YKbL494Mv8Ip3qgy/logo-AVLW2LLWZkI8v845.png" width="60" style="border-radius: 4px;">
        <div>
            <h1 class="ngo-title">NayePankh Foundation</h1>
            <p class="ngo-subtitle">Official AI Assistant • Badalte Bharat ki Nayi Tasveer (UP Govt. Regd 80G/12A NGO)</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Conversation History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display Citations if they exist
        if msg.get("citations"):
            st.markdown("---")
            unique_cits = {c["file"]: c for c in msg["citations"]}.values()
            cit_items = []
            for cit in unique_cits:
                source_label = "Official Source" if not cit["is_synthetic"] else "Internal Record"
                emoji = "✅" if not cit["is_synthetic"] else "📄"
                cit_items.append(f"{emoji} **{cit['file']}** ({source_label})")
            st.markdown("<small>*Sources cited:* " + " | ".join(cit_items) + "</small>", unsafe_allow_html=True)

# -------------------------------------------------------------
# SUGGESTED DEMO QUESTIONS GRID (Always Visible)
# -------------------------------------------------------------

st.write("---")
st.write("📋 **Demo Test Scenarios:**")

col1, col2 = st.columns(2)
with col1:
    if st.button("Q1: Is my donation tax-deductible? (Real fact)", use_container_width=True):
        st.session_state.demo_input = "Is my donation to NayePankh tax-deductible?"
        st.session_state.messages = [] # Clean slate for Q1 to test memory follow-up
        st.rerun()
        
    if st.button("Q2: How many people did the 2023 winter drive reach? (Synthetic)", use_container_width=True):
        st.session_state.demo_input = "How many people did the 2023 winter clothing drive reach?"
        st.rerun()
        
with col2:
    if st.button("Q3: What did the 2024 menstrual campaign do? (Synthetic)", use_container_width=True):
        st.session_state.demo_input = "What did the 2024 menstrual hygiene campaign do?"
        st.rerun()
        
    if st.button("Q4: And how do I actually get that benefit? (Memory test)", use_container_width=True):
        st.session_state.demo_input = "And how do I actually get that benefit?"
        st.rerun()
        
if st.button("Q5: Does NayePankh have an office in Mumbai? (Refusal test - Should refuse)", use_container_width=True):
    st.session_state.demo_input = "Does NayePankh have an office in Mumbai?"
    st.rerun()

st.write("---")

# -------------------------------------------------------------
# USER INPUT HANDLING
# -------------------------------------------------------------

user_query = st.chat_input("Ask about NayePankh's work, donations, tax benefits, or events...")

# If input came from demo buttons
if "demo_input" in st.session_state and st.session_state.demo_input:
    user_query = st.session_state.demo_input
    del st.session_state.demo_input

if user_query:
    # 1. Append user question to UI
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. RAG Pipeline Logic
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        # Check API Key
        if not groq_api_key:
            response_placeholder.markdown("⚠️ **Groq API Key is missing!** Please check your `.env` configuration file.")
            st.session_state.messages.append({
                "role": "assistant",
                "content": "⚠️ Groq API Key is missing! Please check your `.env` configuration file."
            })
        else:
            with st.spinner("Searching files and generating answer..."):
                # Retrieve matching chunks using the robust union strategy
                retrieved_chunks, is_relevant = retrieve_top_k_union(
                    user_query, 
                    st.session_state.messages, 
                    docs, 
                    doc_embeddings, 
                    k_current=3, 
                    k_combined=2, 
                    threshold=similarity_threshold
                )
                
                # Format context string and collect citations
                context_parts = []
                citations = []
                for item in retrieved_chunks:
                    chunk = item["doc"]
                    context_parts.append(f"Source: {chunk['source_file']}\n{chunk['text']}")
                    citations.append({
                        "file": chunk["source_file"],
                        "is_synthetic": chunk["is_synthetic"]
                    })
                
                context_str = "\n\n".join(context_parts)
                
                # Double-guardrail Refusal logic:
                # 1. If retrieval similarity is too low: Refuse immediately
                # 2. Otherwise: LLM answers based strictly on context
                if not is_relevant:
                    refusal_msg = "I couldn't find that in NayePankh's information."
                    response_placeholder.markdown(refusal_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": refusal_msg,
                        "citations": None
                    })
                else:
                    # System prompt instructing LLM to answer strictly based on context
                    SYSTEM_PROMPT = f"""You are the official AI Assistant for NayePankh Foundation, a youth-led Indian NGO (12A/80G registered).
                    
You must answer the user's question based ONLY on the retrieved context chunks provided below.
Do not use any external knowledge or make assumptions outside the provided text.
If the context does not contain the answer, reply exactly: "I couldn't find that in NayePankh's information."

Retrieved Context Chunks:
{context_str}

Guidelines:
1. Provide a direct, helpful, and concise answer.
2. Stick strictly to the facts in the context. Do not invent any numbers, places, or dates.
3. Do not mention "context", "document", "retrieved chunks" or "based on the provided context" in your answer to the user. Speak as the NayePankh AI Assistant.
"""
                    # Send only the last 3 turns of conversation history (6 messages) to avoid rate limits
                    history_to_send = st.session_state.messages[:-1][-6:]
                    
                    groq_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                    for msg in history_to_send:
                        # Exclude citations key from messages sent to Groq
                        groq_messages.append({"role": msg["role"], "content": msg["content"]})
                        
                    # Add current user query
                    groq_messages.append({"role": "user", "content": user_query})
                    
                    try:
                        client = Groq(api_key=groq_api_key)
                        completion = client.chat.completions.create(
                            model="llama-3.1-8b-instant",
                            messages=groq_messages,
                            temperature=0.0,  # Max grounding
                            max_tokens=600
                        )
                        answer = completion.choices[0].message.content.strip()
                        
                        # Double-check refusal in LLM's text output
                        if "I couldn't find that in NayePankh's information" in answer:
                            answer = "I couldn't find that in NayePankh's information."
                            citations = None
                            
                        response_placeholder.markdown(answer)
                        
                        # Append assistant response with citations
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "citations": citations
                        })
                        
                        # Render citations in the current block
                        if citations:
                            st.markdown("---")
                            unique_cits = {c["file"]: c for c in citations}.values()
                            cit_items = []
                            for cit in unique_cits:
                                source_label = "Official Source" if not cit["is_synthetic"] else "Internal Record"
                                emoji = "✅" if not cit["is_synthetic"] else "📄"
                                cit_items.append(f"{emoji} **{cit['file']}** ({source_label})")
                            st.markdown("<small>*Sources cited:* " + " | ".join(cit_items) + "</small>", unsafe_allow_html=True)
                            
                    except Exception as e:
                        err_msg = f"⚠️ Groq API Error: {str(e)}"
                        response_placeholder.markdown(err_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": err_msg
                        })
    
    # Rerun streamlit to clean layout if demo buttons were used
    st.rerun()
