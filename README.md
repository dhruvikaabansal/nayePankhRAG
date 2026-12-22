# NayePankh RAG Chatbot Demo

A lightweight, grounded chatbot built around **NayePankh Foundation** — a youth-led Indian NGO supporting food drives, menstrual-hygiene awareness, clothing distribution, and education. It is a student project, not an official NayePankh service, and four of its five documents are invented sample data.

---

### How RAG Works in 3 Sentences
Retrieval-Augmented Generation (RAG) improves LLM responses by fetching relevant facts from a custom private document library before generating an answer. When a user asks a question, the system searches local text documents for matches using semantic similarity. The most relevant text chunks are then pasted into a prompt sent to the LLM, forcing it to write a response based *only* on that verified factual context rather than relying on its generic training data.

---

### RAG Pipeline Steps
1. **Document Loading & Chunking**: Document files are read, technical metadata headers are stripped, and the content is chunked paragraph-by-paragraph. Each chunk keeps its document title for context. Large paragraphs are split further on sentence boundaries (under 500 characters) to ensure concise and highly focused contexts.
2. **Local Vector Embeddings**: Document chunks are vectorized locally using `sentence-transformers` with the `all-MiniLM-L6-v2` model. The embeddings are loaded once and cached in-memory using Streamlit's `@st.cache_resource` for sub-millisecond retrieval.
3. **Semantic Similarity Search**: When a user submits a question, it is vectorized locally. The system computes a cosine-similarity matrix between the query vector and all cached document vectors using NumPy. The 6 closest chunks are returned, plus the 3 closest to the question combined with the previous one, so a follow-up like "how do I get that?" still finds its subject.
4. **Grounded Prompt Builder**: The retrieved chunks are formatted into a system instructions template. The template strictly commands the LLM to answer the user's query *exclusively* using the retrieved facts and to refuse to answer if the answer is missing.
5. **Generative Chat Completion**: The prompt, the current query, and the last 3 turns of conversation history (to maintain context for follow-up questions) are sent to the Groq API running `openai/gpt-oss-20b` (set `GROQ_MODEL` to change it). The answer is displayed in the UI along with clear citations indicating whether they came from NayePankh's website (real) or sample data (synthetic).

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
   * **Citation**: `01_about_nayepankh.txt` or `02_donor_faq.txt` (real).

2. **Q4: Conversational Memory (Follow-up to Q1)**  
   * **Question**: `And how do I actually get that benefit?`  
   * **Expected response**: Clarifies how to claim the 80G tax benefit (receipt emailed to you after donating, which should be kept for filing).  
   * **Citation**: `02_donor_faq.txt` (sample data).  
   * *Demonstrates*: Short-term conversational memory works seamlessly without losing grounding.

3. **Q2: Grounded Fact from Synthetic Record**  
   * **Question**: `How many people did the 2023 winter clothing drive reach?`  
   * **Expected response**: Around 4,000 people across Delhi (Okhla, Seelampur, etc.) in December 2023.  
   * **Citation**: `04_event_report_2023_winter_clothing_drive.txt` (sample data).  
   * *Demonstrates*: Retrieval is successfully fetching facts that are completely unknown to the general LLM training set.

4. **Q3: Grounded Fact from Second Event Report**  
   * **Question**: `What did the 2024 menstrual hygiene campaign do?`  
   * **Expected response**: Under "Pankh of Dignity", distributed ~6,500 sanitary napkins to ~1,800 women/girls across 12 schools in Delhi-NCR, paired with awareness sessions.  
   * **Citation**: `05_event_report_2024_menstrual_hygiene_campaign.txt` (sample data).

5. **Q5: Double-Guardrail Honest Refusal**  
   * **Question**: `Does NayePankh have an office in Mumbai?`  
   * **Expected response**: `I couldn't find that in NayePankh's information.`  
   * *Demonstrates*: Refusal guardrails prevent hallucinations.

---

### Does it work?

`evaluate.py` asks 25 hand-written questions: 17 the documents answer and 8 they do not.

```bash
python evaluate.py             # retrieval only, no API key needed
python evaluate.py --answers   # also grades the written answers with your Groq key
```

| | Right passage retrieved |
| :--- | :--- |
| First version | 12 / 17 |
| Document titles attached to chunks instead of indexed alone, 6 chunks instead of 3 | 17 / 17 |

Writing it paid off straight away. Bare document titles were taking up retrieval slots, because a title that names NayePankh matches every question that does. The chunk count was chosen on these same questions, so read 17/17 as "no known misses", not as accuracy on new ones.

It also showed that the similarity threshold cannot tell answerable from unanswerable questions. "Who is the CEO of NayePankh?" scores 0.63, higher than several questions the documents do answer. The threshold now only stops unrelated questions, and refusing on-topic ones is left to the LLM.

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
   pip install -r requirements.txt
   ```
2. Set your Groq API Key as an environment variable or create a `.env` file:
   ```env
   GROQ_API_KEY=gsk_your_key_here
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
