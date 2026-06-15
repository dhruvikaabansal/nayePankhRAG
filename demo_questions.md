# Demo Questions — NayePankh RAG Chatbot

Five questions to showcase the system. Four should be answered well (grounded + cited);
one should be correctly refused. These pair directly with the knowledge base docs.

---

## 1. Grounded — basic fact (real doc)
**Q:** "Is my donation to NayePankh tax-deductible?"
**Expected:** Yes — NayePankh is 12A and 80G certified, and 80G gives a 50% deduction
under Indian income tax.
**Should cite:** 01_about_nayepankh.txt and/or 02_donor_faq.txt

## 2. Grounded — only answerable from a SYNTHETIC event report
**Q:** "How many people did the 2023 winter clothing drive reach?"
**Expected:** Around 4,000 people across Delhi (Okhla, Seelampur, etc.) in December 2023.
**Why it's a strong demo:** This fact exists ONLY in your knowledge base, so a correct
answer proves retrieval is doing the work — the LLM could not know it from training.
**Should cite:** 04_event_report_2023_winter_clothing_drive.txt

## 3. Grounded — second event report
**Q:** "What did the 2024 menstrual hygiene campaign do?"
**Expected:** "Pankh of Dignity" — ~6,500 sanitary napkins to ~1,800 women/girls across
12 schools in Delhi-NCR, plus awareness sessions.
**Should cite:** 05_event_report_2024_menstrual_hygiene_campaign.txt

## 4. Grounded — follow-up that tests MEMORY
**Q (after Q1):** "And how do I actually get that benefit?"
**Expected:** The system should understand "that benefit" = the 80G tax deduction, and
explain that an 80G receipt is emailed after donating and should be kept for tax filing.
**Tests:** conversational memory (last few turns kept in context).
**Should cite:** 02_donor_faq.txt

## 5. Refusal — NOT in any document
**Q:** "Does NayePankh have an office in Mumbai?"
**Expected:** "I couldn't find that in NayePankh's information." (No document mentions a
Mumbai office, so the system must NOT invent one.)
**Why it matters:** This is the most important demo beat — it proves the bot is grounded
and won't hallucinate, which is the whole point of RAG for an NGO making real claims.

---

### Tip for the demo
Run them in this order: 1 → 4 (shows memory) → 2 (shows retrieval doing impossible-without-data
work) → 3 → 5 (shows honest refusal). That sequence tells a clear story:
it answers well, remembers context, clearly needs the knowledge base, and refuses to make things up.
