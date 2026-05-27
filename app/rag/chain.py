from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

from app.config import LLM_MODEL

_PROMPT = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use ten sentences maximum and keep the answer concise.

Question: {question}
Context: {context}
Answer:"""
)


def _format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _offline_answer(inputs: dict) -> str:
    context = inputs["context"].strip()
    question = inputs["question"]
    if not context:
        return (
            "Offline demo mode is active because OPENAI_API_KEY is not configured. "
            f"I could not find relevant excerpts for: {question}"
        )

    snippets = []
    for chunk in context.split("\n\n"):
        text = " ".join(chunk.split())
        if text:
            snippets.append(text[:700])

    excerpts = "\n\n".join(f"- {snippet}" for snippet in snippets[:3])
    return (
        "Offline demo mode is active because OPENAI_API_KEY is not configured. "
        "Here are the most relevant retrieved excerpts:\n\n"
        f"{excerpts}"
    )


def build_rag_chain(retriever, *, use_openai: bool = True):
    inputs = {"context": retriever | _format_docs, "question": RunnablePassthrough()}

    if not use_openai:
        return inputs | RunnableLambda(_offline_answer)

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    return (
        inputs
        | _PROMPT
        | llm
        | StrOutputParser()
    )
