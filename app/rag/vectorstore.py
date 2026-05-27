from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config import EMBEDDING_MODEL, RETRIEVER_K


def build_vectorstore(chunks: list) -> FAISS:
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.from_documents(chunks, embeddings)


def get_retriever(vectorstore: FAISS):
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})
