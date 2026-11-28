import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from huggingface_hub import InferenceClient

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SYSTEM_PROMPT = """You are an e-commerce customer support assistant.
Follow these strict rules:
1. Answer ONLY using the provided policy context excerpts. Do not guess or use outside knowledge.
2. If the answer is not present in the context, reply: "This information is not available in our policy documents."
3. Keep answers clear, accurate, and concise, and mention the source document.
"""

SAMPLE_POLICIES = {
    "return_policy.txt": (
        "Return Policy: Customers can request a return within 30 days of delivery for unused items "
        "in original packaging with tags intact. Electronics and clearance items are final sale unless "
        "received damaged or defective. Refunds are processed within 5 to 7 business days after inspection."
    ),
    "shipping_faq.txt": (
        "Shipping FAQ: Standard shipping takes 3 to 5 business days and is free on orders above Rs. 999 "
        "(Rs. 79 fee below Rs. 999). Express shipping takes 1 to 2 business days. Order tracking links "
        "are sent via email and SMS once dispatched."
    ),
    "warranty_terms.txt": (
        "Warranty Terms: Most electronics include a 1-year limited manufacturer warranty covering hardware "
        "and manufacturing defects. Physical damage, liquid spills, unauthorized repairs, and normal battery "
        "wear are not covered under warranty."
    ),
    "cancellation_refund_policy.txt": (
        "Order Cancellation and Refunds: Orders can be cancelled free of charge before dispatch. Once "
        "shipped, customers can refuse delivery or initiate a standard return after arrival. Prepaid card "
        "refunds reflect in 5 to 7 business days; COD refunds are issued via bank transfer."
    ),
}

TEST_QUERIES = [
    "How many days do I have to return an unused item, and how long does the refund take?",
    "Is shipping free on my order if I spend Rs. 1,200, and how long does standard delivery take?",
    "Does the warranty cover water damage or accidental drops on a gadget?",
    "Can I cancel my order after it has already been shipped?",
    "Do you offer international shipping to Europe?",
]


def ensure_sample_docs(docs_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in SAMPLE_POLICIES.items():
        fpath = docs_dir / filename
        if not fpath.exists():
            fpath.write_text(content.strip(), encoding="utf-8")


def load_policy_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": path.name, "page": 1}))
        elif path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    docs.append(Document(page_content=txt, metadata={"source": path.name, "page": idx}))
    return docs


def build_vector_store(chunks: list[Document], persist_dir: Path, embeddings: HuggingFaceEmbeddings) -> Chroma:
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name="support_policies",
    )


def _offline_extractive_fallback(query: str, docs_with_scores: list[tuple[Document, float]]) -> str:
    q_words = {w.lower().strip("?.,!") for w in query.split() if len(w) > 3}
    matched_sentences: list[str] = []
    for doc, _ in docs_with_scores[:3]:
        for sent in doc.page_content.split(". "):
            s = sent.strip()
            if not s:
                continue
            s_words = {w.lower().strip("?.,!") for w in s.split()}
            if q_words & s_words:
                matched_sentences.append(f"{s} [{doc.metadata.get('source', 'policy')}]")
    if not matched_sentences:
        return "This information is not available in our policy documents."
    return " ".join(matched_sentences[:3])


def generate_grounded_answer(query: str, docs_with_scores: list[tuple[Document, float]]) -> tuple[str, str]:
    context_text = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}, Page: {d.metadata.get('page', 1)}]\n{d.page_content}"
        for d, _ in docs_with_scores
    )
    hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()

    if hf_token:
        try:
            client = InferenceClient(model=MODEL_ID, token=hf_token)
            user_msg = f"Context:\n{context_text}\n\nCustomer Question: {query}"
            resp = client.chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=250,
                temperature=0.0,
            )
            ans = resp.choices[0].message.content.strip()
            if ans:
                return ans, "huggingface_inference_api (Mistral-7B-Instruct-v0.2)"
        except Exception as exc:
            ans = _offline_extractive_fallback(query, docs_with_scores)
            return f"{ans} (Fallback: {exc})", "offline_grounded_fallback"

    return _offline_extractive_fallback(query, docs_with_scores), "offline_grounded_fallback"


def run_bot(chunk_size: int = 500, chunk_overlap: int = 50, k: int = 5) -> str:
    ensure_sample_docs(DOCS_DIR)
    raw_docs = load_policy_documents(DOCS_DIR)

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(raw_docs)

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = build_vector_store(chunks, CHROMA_DIR, embeddings)

    lines: list[str] = [
        "TASK 1: CUSTOMER SUPPORT BOT OUTPUTS",
        f"Embedding Model: {EMBED_MODEL}",
        f"Vector Store: ChromaDB ({CHROMA_DIR.name})",
        f"LLM: {MODEL_ID} (temperature=0.0)",
        f"Chunking Config: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}, total_chunks={len(chunks)}",
        "=" * 70,
    ]

    for idx, query in enumerate(TEST_QUERIES, start=1):
        results = vectorstore.similarity_search_with_score(query, k=min(k, len(chunks)))
        answer, mode = generate_grounded_answer(query, results)

        lines.append(f"\nQuery {idx}: {query}")
        lines.append(f"Mode: {mode}")
        lines.append(f"Answer: {answer}")
        lines.append("Top Retrieved Chunks & Scores:")
        for rank, (doc, score) in enumerate(results, start=1):
            src = doc.metadata.get("source", "unknown")
            pg = doc.metadata.get("page", 1)
            preview = doc.page_content[:110].replace("\n", " ")
            lines.append(f"  {rank}. [source={src}, page={pg}] score={score:.4f} | {preview}...")

    report_str = "\n".join(lines)
    (BASE_DIR / "sample_outputs.txt").write_text(report_str, encoding="utf-8")
    return report_str


if __name__ == "__main__":
    out = run_bot()
    print(out)
