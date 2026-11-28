import json
import os
import re
from pathlib import Path
import tiktoken
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CACHE_FILE = BASE_DIR / "chunk_cache.json"
EMBED_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
OPENAI_MODEL = "gpt-4o"

DOCS_CORPUS = [
    Document(
        page_content=(
            "Distributed Storage and Replication: Quorum-based replication writes to W replicas and reads from R replicas "
            "out of N total nodes. When W + R > N, read and write quorums overlap, ensuring clients read the latest "
            "committed write. Asynchronous replication lowers write latency but can expose stale reads during network partitions."
        ),
        metadata={"source": "distributed_systems_notes.pdf", "page": 1, "chunk_id": "c1"},
    ),
    Document(
        page_content=(
            "Caching and Eviction Policies: Least Recently Used (LRU) evicts the item that has not been accessed for the "
            "longest time. Cache hit ratio measures the fraction of lookups served directly from cache rather than backend "
            "storage. Cache stampede occurs when many concurrent requests miss on an expired key simultaneously."
        ),
        metadata={"source": "distributed_systems_notes.pdf", "page": 2, "chunk_id": "c2"},
    ),
    Document(
        page_content=(
            "Vector Indexing and Approximate Nearest Neighbor (ANN): HNSW builds a multi-layer proximity graph for fast "
            "sub-linear search at higher memory cost, while IVF partitions vectors into clusters using k-means to search "
            "only nearby inverted lists. Recall@k measures how many true nearest neighbors appear in the top-k results."
        ),
        metadata={"source": "vector_search_handbook.pdf", "page": 1, "chunk_id": "c3"},
    ),
    Document(
        page_content=(
            "RAG Guardrails and Grounding: Grounded generation constrains the model to facts present in retrieved passages "
            "and requires explicit citations such as [Source N: filename, p.X]. Hallucination checks verify whether each "
            "cited passage actually supports the associated statement rather than relying on parametric guesses."
        ),
        metadata={"source": "vector_search_handbook.pdf", "page": 2, "chunk_id": "c4"},
    ),
]

TEST_QUERIES = [
    "When does a quorum read see the latest committed write in W, R, N replication?",
    "What is a cache stampede, and how does LRU eviction work?",
    "How do HNSW and IVF differ in vector search?",
    "Why is citation validation useful in a RAG pipeline?",
    "What is the exact quantum error correction threshold of a surface code on a 128-qubit chip?",
]


def count_tokens(text: str, model_name: str = "gpt-4o") -> int:
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def get_cached_chunks() -> list[Document]:
    if CACHE_FILE.exists():
        raw = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        return [Document(page_content=item["page_content"], metadata=item["metadata"]) for item in raw]

    splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=40)
    chunks = splitter.split_documents(DOCS_CORPUS)
    CACHE_FILE.write_text(
        json.dumps([{"page_content": d.page_content, "metadata": d.metadata} for d in chunks], indent=2),
        encoding="utf-8",
    )
    return chunks


def extract_citations(answer_text: str) -> list[dict]:
    pattern = re.compile(r"\[Source\s+(\d+):\s*([^,\]]+),\s*p\.([^\]]+)\]", re.IGNORECASE)
    citations = []
    for match in pattern.finditer(answer_text):
        citations.append(
            {
                "source_num": int(match.group(1)),
                "filename": match.group(2).strip(),
                "page": match.group(3).strip(),
                "raw_tag": match.group(0),
            }
        )
    return citations


def validate_claim_against_context(claim: str, chunk_text: str, api_key: str) -> tuple[bool, str]:
    if not chunk_text.strip():
        return False, "No matching chunk text found for cited source."

    prompt = (
        f'Does the following text support this claim: "{claim}"? '
        f'Answer YES or NO with reason.\n\nText:\n{chunk_text}'
    )
    _ = count_tokens(prompt, OPENAI_MODEL)

    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.0,
                max_tokens=120,
                messages=[{"role": "user", "content": prompt}],
            )
            verdict = (resp.choices[0].message.content or "").strip()
            is_valid = verdict.upper().startswith("YES")
            return is_valid, verdict
        except Exception:
            pass

    claim_words = {w.lower().strip(".,:;?!") for w in claim.split() if len(w) > 4}
    ctx_words = {w.lower().strip(".,:;?!") for w in chunk_text.split() if len(w) > 4}
    overlap = claim_words & ctx_words
    if len(overlap) >= 2:
        return True, f"YES - Supported by matching terms in context: {sorted(overlap)[:5]}"
    return False, "NO - Cited source text does not clearly support the claim."


def generate_cited_answer(query: str, retrieved_docs: list[Document], api_key: str) -> tuple[str, int]:
    numbered_blocks = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        src = doc.metadata.get("source", "unknown.pdf")
        pg = doc.metadata.get("page", 1)
        numbered_blocks.append(f"[Source {idx}: {src}, p.{pg}]\n{doc.page_content}")
    context_str = "\n\n".join(numbered_blocks)

    system_msg = (
        "You are a technical assistant. Answer ONLY using the provided sources. "
        "Every factual statement MUST include an inline citation in the exact format [Source N: filename, p.X]. "
        "If the context does not contain the answer, state that it is not found in the provided sources."
    )
    user_msg = f"Sources:\n{context_str}\n\nQuestion: {query}"
    prompt_tokens = count_tokens(system_msg + "\n" + user_msg, OPENAI_MODEL)

    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.0,
                max_tokens=260,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            )
            ans = (resp.choices[0].message.content or "").strip()
            if ans:
                return ans, prompt_tokens
        except Exception:
            pass

    top_doc = retrieved_docs[0]
    src = top_doc.metadata.get("source", "unknown.pdf")
    pg = top_doc.metadata.get("page", 1)
    q_terms = {w.lower().strip("?.,!") for w in query.split() if len(w) > 3}
    matched = [
        s.strip()
        for s in top_doc.page_content.split(". ")
        if s.strip() and (q_terms & {w.lower().strip("?.,!") for w in s.split()})
    ]
    if not matched:
        return f"The provided sources do not contain information on this topic. [Source 1: {src}, p.{pg}]", prompt_tokens
    claim_text = ". ".join(matched[:2]).rstrip(".") + "."
    return f"{claim_text} [Source 1: {src}, p.{pg}]", prompt_tokens


def run_citation_pipeline() -> dict:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    chunks = get_cached_chunks()
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    results_per_query = []
    total_citations = 0
    invalid_citations = 0

    for q_idx, query in enumerate(TEST_QUERIES, start=1):
        retrieved = vectorstore.similarity_search(query, k=3)
        answer, tokens_used = generate_cited_answer(query, retrieved, api_key)
        citations = extract_citations(answer)

        citation_checks = []
        for cit in citations:
            total_citations += 1
            src_idx = cit["source_num"] - 1
            if 0 <= src_idx < len(retrieved):
                target_doc = retrieved[src_idx]
            else:
                target_doc = next(
                    (d for d in chunks if d.metadata.get("source") == cit["filename"]),
                    retrieved[0] if retrieved else Document(page_content="", metadata={}),
                )

            claim_segment = answer.split(cit["raw_tag"])[0].split(".")[-1].strip() or query
            is_valid, reason = validate_claim_against_context(claim_segment, target_doc.page_content, api_key)
            if not is_valid:
                invalid_citations += 1

            citation_checks.append(
                {
                    "citation": cit,
                    "supported": is_valid,
                    "hallucination_flag": not is_valid,
                    "validation_reason": reason,
                    "checked_chunk_preview": target_doc.page_content[:120],
                }
            )

        results_per_query.append(
            {
                "query_id": q_idx,
                "query": query,
                "estimated_prompt_tokens": tokens_used,
                "answer": answer,
                "citations_found": len(citation_checks),
                "validation_results": citation_checks,
            }
        )

    hallucination_rate = round((invalid_citations / total_citations) * 100.0, 2) if total_citations else 0.0
    report = {
        "embedding_model": EMBED_MODEL,
        "vector_store": "FAISS",
        "generator_model": OPENAI_MODEL,
        "total_citations": total_citations,
        "invalid_citations": invalid_citations,
        "hallucination_rate_percent": hallucination_rate,
        "queries": results_per_query,
    }

    out_path = BASE_DIR / "validation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path} | Total Citations: {total_citations} | Invalid: {invalid_citations} | Hallucination Rate: {hallucination_rate}%")
    return report


if __name__ == "__main__":
    run_citation_pipeline()
