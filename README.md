# Module 6 - RAG Pipeline II: Assignment 4

Hands-on implementation of five production-oriented Retrieval-Augmented Generation (RAG) tasks built by **Prajwal M**.

## Repository Structure
- `task1/` — Customer Support Bot (`ChromaDB` + `sentence-transformers/all-MiniLM-L6-v2` + `Mistral-7B-Instruct-v0.2`): `rag_support_bot.py`, `sample_outputs.txt`, `writeup.md`
- `task2/` — Multi-Strategy Retrieval Comparison (`Similarity` vs `MMR` vs `Score Threshold` with `BAAI/bge-small-en-v1.5` & `GPT-3.5-turbo`): `retrieval_comparison.py`, `comparison_report.csv`, `writeup.md`
- `task3/` — Conversational RAG Chatbot with Memory (`LangChain LCEL` + `Ollama` `nomic-embed-text` & `llama3` + `ChromaDB`): `conversational_rag.py`, `chat_transcript.txt`, `writeup.md`
- `task4/` — RAG Pipeline with Citation Validation & Hallucination Detection (`FAISS` + `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` + `GPT-4o` + `tiktoken`): `citation_validator.py`, `validation_report.json`, `writeup.md`
- `task5/` — End-to-End RAG Evaluation (`ChromaDB` + `sentence-transformers/all-mpnet-base-v2` + `Zephyr-7B-beta` + open-source judge): `ragas_evaluation.py`, `eval_results_baseline.csv`, `eval_results_tuned.csv`, `writeup.md`

## Setup & Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Add API keys in a local `.env` file (`HF_TOKEN` and `OPENAI_API_KEY` — never commit `.env` to Git).
3. For Task 3 with local Ollama, run `ollama serve`, `ollama pull nomic-embed-text`, and `ollama pull llama3`.
4. Run each task script (`rag_support_bot.py`, `retrieval_comparison.py`, `conversational_rag.py`, `citation_validator.py`, `ragas_evaluation.py`).
