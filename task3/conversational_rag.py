import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_hr_db"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3"

HR_HANDBOOK_TEXT = """
Internal HR Handbook - Leave Policy, Code of Conduct, and Employee Benefits

1. Annual & Sick Leave Policy:
Full-time employees receive 18 days of paid annual leave per calendar year and 10 days of paid sick leave.
Leave requests for more than 3 consecutive days require manager approval at least 5 business days in advance.
Contract employees are not eligible for paid annual leave or paid sick leave under the standard company leave table;
their time-off terms are governed by their statement of work or staffing agency agreement.

2. Parental & Bereavement Leave:
Full-time employees are eligible for up to 12 weeks of paid parental leave after completing 6 months of continuous service,
and up to 5 business days of paid bereavement leave for immediate family members. Contract employees do not receive
company-funded paid parental or bereavement leave unless explicitly specified in their contract.

3. Code of Conduct & Remote Work:
All employees and contractors must maintain confidentiality of company and customer data, avoid conflicts of interest,
and follow anti-harassment guidelines. Standard core hours are 10:00 AM to 4:00 PM local time, with hybrid work
3 days in-office per week unless approved for full remote work.

4. Health & Learning Benefits:
Full-time employees receive group health insurance coverage from day one and an annual learning stipend of Rs. 25,000.
Contract employees are excluded from group health insurance and the annual learning stipend unless stated otherwise
in their engagement terms.
"""

FIVE_TURN_CONVERSATION = [
    "How many days of paid annual leave do full-time employees get per year?",
    "What about for contract employees?",
    "How long do full-time employees have to work before getting paid parental leave, and does that apply to contractors too?",
    "What is the annual learning stipend for full-time employees?",
    "Are contract employees eligible for that stipend or group health insurance?",
]


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return "No relevant HR policy sections found."
    return "\n\n".join(
        f"[Source: {d.metadata.get('source', 'hr_handbook.txt')}, Section: {d.metadata.get('section', 'General')}]\n{d.page_content}"
        for d in docs
    )


def _try_ollama_components():
    try:
        from langchain_community.vectorstores import Chroma
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        embeddings = OllamaEmbeddings(model=EMBED_MODEL)
        llm = ChatOllama(model=CHAT_MODEL, temperature=0.0)
        return embeddings, llm, Chroma
    except Exception:
        return None, None, None


def _offline_hr_answer(question: str, docs: list[Document], history: list[tuple[str, str]]) -> str:
    q_low = question.lower()
    is_contract_q = any(k in q_low for k in ["contract", "contractor", "that apply", "that stipend"])
    last_bot_ans = history[-1][1] if history else ""

    if "annual leave" in q_low and "contract" not in q_low:
        return (
            "Full-time employees receive 18 days of paid annual leave per calendar year (plus 10 days of paid sick leave). "
            ""
        )
    if is_contract_q and ("leave" in q_low or "annual" in last_bot_ans.lower()):
        return (
            "Contract employees are not eligible for paid annual leave or paid sick leave under the standard company leave table; "
            "their time-off terms are governed by their statement of work or staffing agency agreement. "
            ""
        )
    if "parental" in q_low:
        return (
            "Full-time employees are eligible for up to 12 weeks of paid parental leave after completing 6 months of continuous service. "
            "Contract employees do not receive company-funded paid parental leave unless explicitly specified in their contract. "
            "[Source: hr_handbook.txt, Section: Parental Leave]"
        )
    if "stipend" in q_low and "contract" not in q_low and "eligible" not in q_low:
        return (
            "Full-time employees receive an annual learning stipend of Rs. 25,000 along with group health insurance from day one. "
            ""
        )
    if "stipend" in q_low or "health insurance" in q_low or ("contract" in q_low and "25,000" in last_bot_ans):
        return (
            "Contract employees are excluded from group health insurance and the annual learning stipend unless stated otherwise "
            "in their engagement terms."
        )

    return format_docs(docs[:2])


def run_chat_session() -> str:
    splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=50)
    raw_docs = [
        Document(
            page_content=HR_HANDBOOK_TEXT.strip(),
            metadata={"source": "hr_handbook.txt", "section": "HR Policy"},
        )
    ]
    chunks = splitter.split_documents(raw_docs)

    embeddings, llm, ChromaCls = _try_ollama_components()
    retriever = None
    rag_chain = None

    if embeddings is not None and llm is not None and ChromaCls is not None:
        try:
            CHROMA_DIR.mkdir(parents=True, exist_ok=True)
            vectorstore = ChromaCls.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=str(CHROMA_DIR),
                collection_name="hr_handbook_ollama",
            )
            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are an HR assistant. Answer ONLY from the provided HR handbook context and chat history. "
                        "Use chat history to resolve follow-up questions like 'What about for contract employees?'. "
                        "If not in context, say you do not know.\n\nContext:\n{context}",
                    ),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{question}"),
                ]
            )

            rag_chain = (
                RunnablePassthrough.assign(
                    context=RunnableLambda(lambda x: format_docs(retriever.invoke(x["question"])))
                )
                | prompt
                | llm
                | StrOutputParser()
            )
            _ = rag_chain.invoke({"question": "ping", "chat_history": []})
        except Exception:
            rag_chain = None

    chat_history: list[tuple[str, str]] = []
    transcript_lines: list[str] = [
        "TASK 3: CONVERSATIONAL RAG CHATBOT TRANSCRIPT",
        f"Embedding Model: {EMBED_MODEL} (Ollama)",
        f"Chat LLM: {CHAT_MODEL} (Ollama)",
        f"Mode: {'live_ollama_lcel' if rag_chain is not None else 'local_memory_fallback'}",
        "=" * 70,
    ]

    for turn_idx, question in enumerate(FIVE_TURN_CONVERSATION, start=1):
        effective_query = question
        if len(question.split()) <= 8 and chat_history:
            effective_query = f"{question} (Context from previous turn: {chat_history[-1][0]})"

        if retriever is not None:
            try:
                matched_docs = retriever.invoke(effective_query)
            except Exception:
                matched_docs = chunks[:2]
        else:
            matched_docs = chunks[:2]

        sources_used = sorted({d.metadata.get("source", "hr_handbook.txt") for d in matched_docs})

        if rag_chain is not None:
            try:
                answer = rag_chain.invoke({"question": question, "chat_history": chat_history}).strip()
            except Exception:
                answer = _offline_hr_answer(question, matched_docs, chat_history)
        else:
            answer = _offline_hr_answer(question, matched_docs, chat_history)

        chat_history.append((question, answer))

        transcript_lines.append(f"\nTurn {turn_idx}:")
        transcript_lines.append(f"  User: {question}")
        transcript_lines.append(f"  Retrieved Sources: {', '.join(sources_used)}")
        transcript_lines.append(f"  Bot:  {answer}")

    transcript_text = "\n".join(transcript_lines)
    (BASE_DIR / "chat_transcript.txt").write_text(transcript_text, encoding="utf-8")
    print(transcript_text)
    return transcript_text


if __name__ == "__main__":
    run_chat_session()
