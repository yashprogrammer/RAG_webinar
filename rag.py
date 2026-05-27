"""Simple RAG pipeline: load docs → chunk → embed → retrieve → generate."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent
DEFAULT_DOC = ROOT / "Agentic AI.txt"

PROMPT = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use ten sentences maximum and keep the answer concise.

Question: {question}
Context: {context}
Answer:"""
)


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_vectorstore(doc_path: Path) -> FAISS:
    documents = TextLoader(str(doc_path), encoding="utf-8").load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20,
    ).split_documents(documents)

    embeddings = OpenAIEmbeddings()
    return FAISS.from_documents(chunks, embeddings)


def build_rag_chain(vectorstore: FAISS):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


def main() -> None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in your environment or a .env file.")

    parser = argparse.ArgumentParser(description="Run a simple RAG query.")
    parser.add_argument(
        "question",
        nargs="?",
        default="What are the key characteristics of Agentic AI?",
        help="Question to ask over the document",
    )
    parser.add_argument(
        "--doc",
        type=Path,
        default=DEFAULT_DOC,
        help="Path to the source text file",
    )
    args = parser.parse_args()

    if not args.doc.exists():
        raise SystemExit(f"Document not found: {args.doc}")

    print(f"Loading: {args.doc.name}")
    vectorstore = build_vectorstore(args.doc)
    chain = build_rag_chain(vectorstore)

    print(f"\nQuestion: {args.question}\n")
    answer = chain.invoke(args.question)
    print(f"Answer:\n{answer}")


if __name__ == "__main__":
    main()
