# Task 5 Write-Up: RAGAS Evaluation Analysis (Baseline vs. Tuned)

Evaluating the ChromaDB + sentence-transformers/all-mpnet-base-v2 + Zephyr-7B-beta pipeline across 10 test questions (5 in-scope SRE policy questions and 5 out-of-scope questions) highlights clear differences between retrieval coverage, prompt strictness, and grounding accuracy.

### Baseline vs. Tuned Configuration
In the baseline configuration (larger chunk window, lower overlap, smaller k, and a less restrictive prompt), broader chunks and smaller k occasionally missed specific policy details or allowed looser responses on out-of-scope questions. In the tuned configuration (smaller chunk size, stronger overlap, higher k, and a stricter grounding and abstention prompt), targeted passage retrieval improved and the model abstained more reliably on questions outside the manual.

### Hardest Metric to Improve & Why
Context precision is typically one of the hardest metrics to tune cleanly because raising k to improve context recall can also bring in chunks that are only partially related to a specific question. Balancing chunk_size, overlap, k, and prompt instructions across both in-scope and out-of-scope queries is necessary so recall gains do not dilute precision.

### What a Faithfulness Score of 0.6 Indicates
A faithfulness score of 0.6 indicates that roughly 60% of the claims in the generated answers are directly supported by the retrieved context passages, while the remaining share may be weakly supported, extrapolated, or only partially grounded. In a production setting, a 0.6 score signals that prompt grounding rules, chunk relevance, or out-of-scope refusal logic should be tightened before launch.
