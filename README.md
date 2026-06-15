# NayePankh RAG Chatbot Demo

A lightweight, grounded chatbot built for **NayePankh Foundation** — a youth-led Indian NGO supporting food drives, menstrual-hygiene awareness, clothing distribution, and education.

---

### How RAG Works in 3 Sentences
Retrieval-Augmented Generation (RAG) improves LLM responses by fetching relevant facts from a custom private document library before generating an answer. When a user asks a question, the system searches local text documents for matches using semantic similarity. The most relevant text chunks are then pasted into a prompt sent to the LLM, forcing it to write a response based *only* on that verified factual context rather than relying on its generic training data.

---

### RAG Pipeline Steps
1. **Document Loading & Chunking**: Document files are read, technical metadata headers are stripped, and the content is chunked paragraph-by-paragraph. Large paragraphs are split further on sentence boundaries (under 500 characters) to ensure concise and highly focused contexts.
2. **Local Vector Embeddings**: Document chunks are vectorized locally using `sentence-transformers` with the `all-MiniLM-L6-v2` model. The embeddings are loaded once and cached in-memory using Streamlit's `@st.cache_resource` for sub-millisecond retrieval.
3. **Semantic Similarity Search**: When a user submits a question, it is vectorized locally. The system computes a cosine-similarity matrix between the query vector and all cached document vectors using NumPy. The top $K$ ($K=4$) closest text chunks are returned.
4. **Grounded Prompt Builder**: The retrieved chunks are formatted into a system instructions template. The template strictly commands the LLM to answer the user's query *exclusively* using the retrieved facts and to refuse to answer if the answer is missing.
5. **Generative Chat Completion**: The prompt, the current query, and the last 3 turns of conversation history (to maintain context for follow-up questions) are sent to the Groq API running a Llama model (`llama-3.1-8b-instant`). The answer is displayed in the UI along with clear citations indicating whether they came from *Official Sources* (Real) or *Internal Records* (Synthetic).

---

### Architectural Decisions (Scope Choices)
- **Local Embeddings**: The embedding step runs completely locally using `all-MiniLM-L6-v2` via PyTorch on CPU. Running embeddings locally eliminates external network requests and API billing costs for search, making it secure and cost-efficient.
- **In-Memory Vectors**: Because the NayePankh knowledge base is small (under 100 paragraphs), using a full vector database (like Pinecone, Qdrant, or Chroma) is unnecessary overhead. Storing vectors as a simple in-memory NumPy matrix allows for sub-millisecond similarity calculations with zero database hosting or configuration requirements.

---

### Knowledge Base Provenance

| Document Name | Type | Description |
| :--- | :--- | :--- |
| `01_about_nayepankh.txt` | **Real** | Foundation history (founded 2021), registration status, primary programs, and contact info adapted from NayePankh's official public website. |
| `02_donor_faq.txt` | **Synthetic** | Frequently asked questions regarding donation methods, tax-deduction instructions, receipt emails, and impact examples. |
| `03_volunteer_handbook.txt` | **Synthetic** | Guide for onboarding new volunteers, detailing roles, orientation, time commitments, and codes of conduct. |
| `04_event_report_2023_winter_clothing_drive.txt` | **Synthetic** | Past campaign report details: reached ~4,000 people across Delhi, distributed blankets/warm clothes. |
| `05_event_report_2024_menstrual_hygiene_campaign.txt` | **Synthetic** | Past campaign report details: distributed ~6,500 sanitary napkins to ~1,800 girls in 12 schools under "Pankh of Dignity". |

---

### 📋 Demo Questions Sequence

Verify the chatbot's performance using these 5 questions in the specified order to showcase different features:

1. **Q1: Grounded Basic Fact (Real Source)**  
   * **Question**: `Is my donation to NayePankh tax-deductible?`  
   * **Expected response**: Yes, NayePankh is 12A/80G certified, allowing a 50% deduction.  
   * **Citation**: `01_about_nayepankh.txt` or `02_donor_faq.txt` (Official Source).

2. **Q4: Conversational Memory (Follow-up to Q1)**  
   * **Question**: `And how do I actually get that benefit?`  
   * **Expected response**: Clarifies how to claim the 80G tax benefit (receipt emailed to you after donating, which should be kept for filing).  
   * **Citation**: `02_donor_faq.txt` (Synthetic Record).  
   * *Demonstrates*: Short-term conversational memory works seamlessly without losing grounding.

3. **Q2: Grounded Fact from Synthetic Record**  
   * **Question**: `How many people did the 2023 winter clothing drive reach?`  
   * **Expected response**: Around 4,000 people across Delhi (Okhla, Seelampur, etc.) in December 2023.  
   * **Citation**: `04_event_report_2023_winter_clothing_drive.txt` (Synthetic Record).  
   * *Demonstrates*: Retrieval is successfully fetching facts that are completely unknown to the general LLM training set.

4. **Q3: Grounded Fact from Second Event Report**  
   * **Question**: `What did the 2024 menstrual hygiene campaign do?`  
   * **Expected response**: Under "Pankh of Dignity", distributed ~6,500 sanitary napkins to ~1,800 women/girls across 12 schools in Delhi-NCR, paired with awareness sessions.  
   * **Citation**: `05_event_report_2024_menstrual_hygiene_campaign.txt` (Synthetic Record).

5. **Q5: Double-Guardrail Honest Refusal**  
   * **Question**: `Does NayePankh have an office in Mumbai?`  
   * **Expected response**: `I couldn't find that in NayePankh's information.`  
   * *Demonstrates*: Refusal guardrails prevent hallucinations.

---

### What I'd Add with More Time
1. **Query Expansion / Rephrasing**: Use an LLM sub-step to rephrase conversation history and the user question into a clean standalone search query (handling complex references like "that benefit" more robustly than concatenation).
2. **Metadata Filtering**: Enable hard filters by source type (e.g., searching *only* event reports vs *only* donor docs) via UI controls in the Streamlit sidebar.
3. **Advanced Chunking**: Implement semantic-chunking strategies that split documents on actual topic shifts rather than paragraphs, ensuring no boundary facts are cut in half.
4. **Hybrid Search**: Combine semantic search with BM25 keyword search to ensure specific named entities (like phone numbers, email addresses, or exact names) are matched perfectly every time.
5. **Local LLM Hosting**: Run a local GGUF model (like Llama-3-8B-Instruct via `llama.cpp`) to make the entire application 100% offline, removing any dependency on external API keys.

---

### How to Run
1. Install dependencies:
   ```bash
   pip install streamlit sentence-transformers numpy groq python-dotenv
   ```
2. Set your Groq API Key as an environment variable or create a `.env` file:
   ```env
   GROQ_API_KEY=gsk_your_key_here
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
4. Or, simply launch `app.py` and input your Groq API Key directly in the sidebar!
