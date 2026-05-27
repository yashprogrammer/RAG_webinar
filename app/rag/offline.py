import re
from collections import Counter

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field, PrivateAttr

from app.config import RETRIEVER_K

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "with",
}


def _tokens(text: str) -> Counter[str]:
    return Counter(
        token.lower()
        for token in _TOKEN_RE.findall(text)
        if token.lower() not in _STOPWORDS
    )


class LexicalRetriever(BaseRetriever):
    documents: list[Document] = Field(default_factory=list)
    k: int = RETRIEVER_K

    _document_tokens: list[Counter[str]] = PrivateAttr(default_factory=list)

    def model_post_init(self, __context) -> None:
        self._document_tokens = [_tokens(doc.page_content) for doc in self.documents]

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return self.documents[: self.k]

        scored: list[tuple[int, int, Document]] = []
        for index, (doc, doc_tokens) in enumerate(zip(self.documents, self._document_tokens)):
            score = sum(min(count, doc_tokens.get(token, 0)) for token, count in query_tokens.items())
            if score:
                scored.append((score, index, doc))

        scored.sort(key=lambda item: (-item[0], item[1]))
        if not scored:
            return self.documents[: self.k]
        return [doc for _, _, doc in scored[: self.k]]


def build_lexical_retriever(chunks: list[Document]) -> LexicalRetriever:
    return LexicalRetriever(documents=chunks, k=RETRIEVER_K)
