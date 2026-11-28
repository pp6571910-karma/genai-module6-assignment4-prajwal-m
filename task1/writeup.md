# Task 1 Write-Up: Chunk Size & Retrieval Quality

For the customer support RAG assistant built on `sentence-transformers/all-MiniLM-L6-v2` and ChromaDB (`k=5`), a chunk size of **500 characters** with an **overlap of 50 characters** provided the strongest balance between retrieval precision and context completeness across policy documents such as return rules, shipping FAQs, warranty exclusions, and order cancellations.

Policy documents are structured as short, rule-focused paragraphs covering specific conditions (such as return windows, order value thresholds, or warranty exclusions). When chunk size is set too small (for example, 150–200 characters), individual policy rules get split mid-sentence or separated from key qualifiers like exceptions and timelines, forcing the retriever to pull extra fragments and increasing noise. Conversely, very large chunks (such as 1,200+ characters) bundle unrelated policy clauses together, diluting embedding similarity scores and adding irrelevant tokens to the prompt sent to `Mistral-7B-Instruct-v0.2` at `temperature=0.0`.

A 500-character recursive split with a 50-character overlap keeps each policy rule intact with surrounding context while preserving high semantic focus during cosine/distance matching, improving grounded answer accuracy and source attribution.
