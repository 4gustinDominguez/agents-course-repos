import json
import math
import os
import re
from dataclasses import dataclass, field
from urllib.request import Request, urlopen

import datasets
from rank_bm25 import BM25Okapi
from smolagents import Tool


@dataclass(slots=True)
class GuestDocument:
    page_content: str
    metadata: dict[str, str] = field(default_factory=dict)


TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = {
    "a", "an", "and", "are", "about", "can", "could", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "please",
    "tell", "that", "the", "their", "them", "there", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "you",
}
RRF_CONSTANT = 60
MIN_SEMANTIC_SIMILARITY = 0.5


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOP_WORDS
    ]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot_product / (left_norm * right_norm)


class HybridGuestRetriever:
    """Combine lexical BM25 search with local Ollama embedding search."""

    def __init__(
        self,
        docs: list[GuestDocument],
        embedding_model: str | None = None,
        ollama_base_url: str | None = None,
    ):
        self.docs = docs
        self.doc_tokens = [tokenize(doc.page_content) for doc in docs]
        self.bm25 = BM25Okapi(self.doc_tokens)
        self.embedding_model = embedding_model or os.getenv(
            "OLLAMA_EMBED_MODEL", "mxbai-embed-large"
        )
        self.ollama_base_url = (
            ollama_base_url
            or os.getenv("OLLAMA_EMBED_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.doc_embeddings = None

        try:
            # mxbai recommends this instruction prefix for retrieval queries.
            self.doc_embeddings = self._embed(
                [doc.page_content for doc in docs]
            )
        except Exception as error:
            print(
                f"Local semantic index unavailable ({error}); "
                "using BM25 search only."
            )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps(
            {"model": self.embedding_model, "input": texts}
        ).encode("utf-8")
        request = Request(
            f"{self.ollama_base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        return result["embeddings"]

    def search(self, query: str, k: int = 3) -> list[GuestDocument]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        bm25_scores = self.bm25.get_scores(query_tokens)
        lexical_matches = [
            index
            for index, tokens in enumerate(self.doc_tokens)
            if set(query_tokens).intersection(tokens)
        ]
        lexical_matches.sort(key=lambda index: bm25_scores[index], reverse=True)

        semantic_matches: list[int] = []
        if self.doc_embeddings is not None:
            query_text = (
                "Represent this sentence for searching relevant passages: "
                f"{query}"
            )
            try:
                query_embedding = self._embed([query_text])[0]
                semantic_scores = [
                    cosine_similarity(query_embedding, embedding)
                    for embedding in self.doc_embeddings
                ]
                semantic_matches = [
                    index
                    for index, score in enumerate(semantic_scores)
                    if score >= MIN_SEMANTIC_SIMILARITY
                ]
                semantic_matches.sort(
                    key=lambda index: semantic_scores[index], reverse=True
                )
            except Exception as error:
                print(
                    f"Local semantic query failed ({error}); "
                    "continuing with BM25 search."
                )
                self.doc_embeddings = None

        if not lexical_matches and not semantic_matches:
            return []

        # Reciprocal Rank Fusion combines the two independent result lists.
        fused_scores: dict[int, float] = {}
        for ranked_results in (lexical_matches, semantic_matches):
            for rank, index in enumerate(ranked_results, start=1):
                fused_scores[index] = fused_scores.get(index, 0.0) + (
                    1 / (RRF_CONSTANT + rank)
                )

        ranked_indexes = sorted(
            fused_scores, key=fused_scores.get, reverse=True
        )[:k]
        return [self.docs[index] for index in ranked_indexes]


class GuestInfoRetrieverTool(Tool):
    name = "guest_info_retriever"
    description = (
        "Searches the official gala guest roster using both exact-word BM25 and "
        "semantic similarity, returning up to three records as plain text. Use this "
        "first for questions about a guest. If the result starts with NO_MATCH, the "
        "person is not in this roster: use wikipedia_search for stable biographical "
        "facts or web_search for recent information. Cite those sources and keep "
        "external facts separate from roster data. The result is not a list or dictionary."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The name or relation of the guest you want information about.",
        }
    }
    output_type = "string"

    def __init__(self, docs):
        self.is_initialized = False
        self.retriever = HybridGuestRetriever(docs)

    def forward(self, query: str):
        results = self.retriever.search(query)
        if results:
            return "\n\n".join(
                f"Source: {doc.metadata.get('source', 'unspecified')}\n{doc.page_content}"
                for doc in results
            )
        return (
            "NO_MATCH: The guest roster contains no relevant record for this query. "
            "This does not prove that the person does not exist. Use web_search for "
            "public information and cite the source URLs."
        )


def load_guest_dataset():
    # Load the dataset
    guest_dataset = datasets.load_dataset("agents-course/unit3-invitees", split="train")

    # Convert dataset entries into Document objects
    docs = [
        GuestDocument(
            page_content="\n".join(
                [
                    f"Name: {guest['name']}",
                    f"Relation: {guest['relation']}",
                    f"Description: {guest['description']}",
                    f"Email: {guest['email']}",
                ]
            ),
            metadata={
                "name": guest["name"],
                "source": "Hugging Face dataset agents-course/unit3-invitees",
            },
        )
        for guest in guest_dataset
    ]

    # Return the tool
    return GuestInfoRetrieverTool(docs)
