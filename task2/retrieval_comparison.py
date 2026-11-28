import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_bge_db"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OPENAI_MODEL = "gpt-3.5-turbo"

CORPUS_TEXT = """
Retrieval-Augmented Generation (RAG) combines dense or sparse information retrieval with large language model generation to ground responses in external knowledge sources. Unlike pure parametric generation, RAG retrieves relevant text passages at query time and supplies them in the prompt so the model can cite factual details and reduce hallucinations.

Document chunking divides source material into smaller passages before embedding. Recursive character splitting preserves paragraph and sentence boundaries while targeting a fixed character window and overlap. Proper chunk sizing ensures each chunk retains enough context to answer a question without packing unrelated topics together.

Dense vector embeddings map chunks into a high-dimensional semantic space where semantically similar passages lie close together. Models such as BAAI/bge-small-en-v1.5 are trained on retrieval tasks and produce strong representations for passage ranking and semantic search.

Standard top-k similarity search retrieves the k chunks with the highest similarity or lowest distance to the query. While fast and effective for direct lookups, top-k similarity can return near-duplicate chunks from the same paragraph, reducing diversity across retrieved context.

Maximal Marginal Relevance (MMR) balances query relevance with diversity among selected documents. Controlled by fetch_k candidate passages and a diversity lambda parameter, MMR penalizes redundancy so the top-k set covers complementary facets of a topic.

Similarity score threshold filtering returns only passages meeting a minimum relevance score cutoff. When a query is off-topic or no passage exceeds the threshold, threshold retrieval returns fewer or zero chunks, helping prevent low-relevance context from polluting generation.
"""

TEST_QUERIES = [
    "How does RAG reduce hallucinations compared to parametric generation?",
    "Why can top-k similarity search return redundant chunks, and how does MMR help?",
    "How does similarity score threshold filtering behave on off-topic questions?",
    "What role does recursive character splitting play during document chunking?",
    "Why is BAAI/bge-small-en-v1.5 suitable for retrieval tasks?",
]


def build_bge_vectorstore(chunks: list[Document], persist_dir: Path, embeddings: HuggingFaceEmbeddings) -> Chroma:
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name="rag_comparison_bge",
    )


def _compute_diversity_score(docs: list[Document]) -> float:
    if len(docs) <= 1:
        return 1.0 if len(docs) == 1 else 0.0
    token_sets = [set(d.page_content.lower().split()) for d in docs]
    overlaps: list[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = token_sets[i] | token_sets[j]
            jaccard = (len(token_sets[i] & token_sets[j]) / len(union)) if union else 0.0
            overlaps.append(1.0 - jaccard)
    return round(sum(overlaps) / len(overlaps), 3) if overlaps else 1.0


def _synthesize_answer(query: str, top3_docs: list[Document]) -> tuple[str, str]:
    if not top3_docs:
        return "No relevant context met the retrieval threshold to answer reliably.", "no_context_fallback"

    context_block = "\n\n".join(
        f"[{i+1}] {d.page_content}" for i, d in enumerate(top3_docs)
    )
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.0,
                max_tokens=200,
                messages=[
                    {
                        "role": "system",
                        "content": "Answer the user question strictly using the provided context chunks. Be concise and accurate.",
                    },
                    {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"},
                ],
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return content, f"openai:{OPENAI_MODEL}"
        except Exception as exc:
            pass

    q_terms = {w.strip("?.,!").lower() for w in query.split() if len(w) > 3}
    points: list[str] = []
    for d in top3_docs:
        for sent in d.page_content.split(". "):
            s = sent.strip()
            if not s:
                continue
            s_terms = {w.strip("?.,!").lower() for w in s.split()}
            if q_terms & s_terms:
                points.append(s)
    if not points:
        points = [top3_docs[0].page_content.split(". ")[0].strip()]
    return " ".join(points[:2]), "grounded_extractive_fallback"


def run_benchmark() -> pd.DataFrame:
    splitter = RecursiveCharacterTextSplitter(chunk_size=380, chunk_overlap=40)
    raw_docs = [
        Document(
            page_content=CORPUS_TEXT.strip(),
            metadata={"source": "rag_retrieval_guide.md", "page": 1},
        )
    ]
    chunks = splitter.split_documents(raw_docs)

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = build_bge_vectorstore(chunks, CHROMA_DIR, embeddings)

    sim_retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    mmr_retriever = vectorstore.as_retriever(
        search_type="mmr", search_kwargs={"k": 5, "fetch_k": min(20, len(chunks)), "lambda_mult": 0.5}
    )
    thresh_retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.25, "k": 5}
    )

    strategies = {
        "similarity_k5": sim_retriever,
        "mmr_k5_fetch20": mmr_retriever,
        "score_threshold": thresh_retriever,
    }

    rows: list[dict] = []
    for q_idx, query in enumerate(TEST_QUERIES, start=1):
        scored_hits = vectorstore.similarity_search_with_relevance_scores(query, k=min(5, len(chunks)))
        score_map = {doc.page_content[:80]: round(float(score), 4) for doc, score in scored_hits}

        for strat_name, retriever in strategies.items():
            docs = retriever.invoke(query)
            scores = [score_map.get(d.page_content[:80], 0.0) for d in docs]
            top3 = docs[:3]
            answer, mode = _synthesize_answer(query,
