# Task 4 Write-Up: Prompt Engineering for Citation Accuracy & Hallucination Reduction

To reduce hallucinated claims and fabricated source citations in the FAISS + `multi-qa-MiniLM-L6-cos-v1` + `GPT-4o` pipeline, prompt constraints were tightened around strict context grounding, explicit source numbering, and explicit abstention when facts are missing.

**Before (Weak Citation Prompt):**
Early prompts asked the model to *"answer the question and cite your sources"* without fixing the citation syntax or penalizing unsupported statements. As a result, the model occasionally merged facts from multiple chunks under a single tag or used loose labels that made automated citation parsing and source verification unreliable.

**After (Strict Grounded Citation Prompt):**
The revised system prompt explicitly instructs the model to *"Answer ONLY using the provided sources"*, enforce the `[Source N: filename, p.X]` format tied directly to numbered context blocks, and abstain when the answer is absent rather than guessing from pretraining knowledge. Pairing this with chunk caching (`chunk_cache.json`), `tiktoken` token counting, and a claim-level validation step (`YES` / `NO` check against the cited chunk text) catches any unsupported statement and flags it in `validation_report.json`, giving clear visibility into citation reliability and hallucination rate.
