import os
import streamlit as st
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

from rag import (
    DEFAULT_THRESHOLD,
    REFUSAL,
    generate_answer,
    load_and_chunk_documents,
    retrieve_top_k_union,
    text_to_embed,
)

# Load environment variables (.env)
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="NayePankh demo assistant",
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

def encode(texts):
    return load_embedding_model().encode(texts, convert_to_numpy=True)

@st.cache_data
def load_documents():
    return load_and_chunk_documents()

@st.cache_data
def embed_documents(texts):
    """Keyed on the text itself, so editing a document refreshes its vectors."""
    return encode(list(texts))

def source_line(citations):
    """One line naming each source once. Sample data is never shown as official."""
    items = []
    for cit in {c["file"]: c for c in citations}.values():
        label, emoji = ("Sample data", "🧪") if cit["is_synthetic"] else ("From NayePankh's website", "✅")
        items.append(f"{emoji} **{cit['file']}** ({label})")
    return "<small>*Sources cited:* " + " | ".join(items) + "</small>"

# -------------------------------------------------------------
# APP INITS & DATA LOADING
# -------------------------------------------------------------

# Load documents and compute embeddings
docs = load_documents()
doc_embeddings = embed_documents(tuple(text_to_embed(d) for d in docs))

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
    st.markdown("### 🦅 NayePankh demo assistant")
    st.write("This chatbot demonstrates a grounded Retrieval-Augmented Generation (RAG) pipeline.")
    st.info("Four of its five documents are made-up sample data. Check the NayePankh website before relying on an answer.")
    
    st.markdown("---")
    st.write("**NGO details:**")
    st.write("• Registered 12A & 80G Charity")
    st.write("• Guiding Line: *Badalte Bharat ki Nayi Tasveer*")
    st.write("• Founded: 28 March 2021")
    
    st.markdown("---")
    st.write("**Parameters:**")
    similarity_threshold = st.slider(
        "Refusal Sensitivity Level",
        min_value=0.05,
        max_value=0.60,
        value=DEFAULT_THRESHOLD,
        step=0.01,
        help="Higher values make refusal more strict. Recommended value: 0.15"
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
            <p class="ngo-subtitle">Demo assistant • a student project, not an official NayePankh service</p>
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
            st.markdown(source_line(msg["citations"]), unsafe_allow_html=True)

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
                    encode,
                    user_query, 
                    st.session_state.messages, 
                    docs, 
                    doc_embeddings, 
                    threshold=similarity_threshold
                )
                
                citations = [
                    {"file": item["doc"]["source_file"], "is_synthetic": item["doc"]["is_synthetic"]}
                    for item in retrieved_chunks[:3]  # the closest matches
                ]

                # Double-guardrail Refusal logic:
                # 1. If retrieval similarity is too low: Refuse immediately
                # 2. Otherwise: LLM answers based strictly on context
                if not is_relevant:
                    refusal_msg = REFUSAL
                    response_placeholder.markdown(refusal_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": refusal_msg,
                        "citations": None
                    })
                else:
                    try:
                        answer, refused = generate_answer(
                            Groq(api_key=groq_api_key),
                            user_query,
                            st.session_state.messages[:-1],
                            retrieved_chunks,
                        )
                        if refused:
                            citations = None
                        response_placeholder.markdown(answer)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "citations": citations
                        })
                    except Exception as e:
                        err_msg = f"⚠️ Groq API Error: {str(e)}"
                        response_placeholder.markdown(err_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": err_msg
                        })
    
    # Rerun streamlit to clean layout if demo buttons were used
    st.rerun()
