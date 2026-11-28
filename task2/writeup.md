# Task 2 Write-Up: Production Retrieval Strategy Recommendation

For a production customer support bot built on `BAAI/bge-small-en-v1.5` and a local vector store, **Maximal Marginal Relevance (MMR)** (`k=5, fetch_k=20`) paired with a **safety/relevance guard** is the strongest overall recommendation, with **similarity score threshold filtering** acting as a valuable guardrail for off-topic or low-confidence queries.

Pure top-k similarity search (`k=5`) is fast and retrieves the closest semantic matches first, making it dependable for direct factual questions. However, when multiple chunks from the same policy or technical section share high similarity, standard top-k often returns redundant passages that waste context tokens without adding new facts.

MMR resolves this redundancy by fetching a wider candidate pool (`fetch_k=20`) and selecting chunks that balance relevance to the customer's question with diversity across the returned set. In customer support scenarios—where a single question such as returns, exchanges, or refunds may depend on two or three related policy clauses—MMR surfaces complementary context more reliably than raw similarity alone. Score threshold filtering complements this by preventing low-relevance passages from entering the prompt, though a fixed cutoff must be calibrated carefully so valid edge-case questions are not accidentally dropped.
