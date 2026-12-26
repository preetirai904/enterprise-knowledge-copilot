"""LlamaIndex ingestion into a Qdrant hybrid (dense + sparse) collection with incremental sync."""
from __future__ import annotations

import os

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import NodeWithScore
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from .embeddings import get_embedding, sparse_vectors, tokens


class KnowledgeIndex:
    def __init__(self, collection: str = "nimbus"):
        self.embed_model, self.embed_name = get_embedding()
        url = os.getenv("QDRANT_URL")
        self.client = (QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
                       if url else QdrantClient(location=":memory:"))
        self.backend = "Qdrant server" if url else "Qdrant in-memory"
        # The docstore lives in memory, so start from an empty collection to avoid duplicates.
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)
        self.store = QdrantVectorStore(
            collection_name=collection,
            client=self.client,
            enable_hybrid=True,
            sparse_doc_fn=sparse_vectors,
            sparse_query_fn=sparse_vectors,
            sparse_config=models.SparseVectorParams(modifier=models.Modifier.IDF),
        )
        self.pipeline = IngestionPipeline(
            transformations=[MarkdownNodeParser(), SentenceSplitter(chunk_size=256, chunk_overlap=32),
                             self.embed_model],
            vector_store=self.store,
            docstore=SimpleDocumentStore(),
            docstore_strategy=DocstoreStrategy.UPSERTS_AND_DELETE,
        )
        self.index = VectorStoreIndex.from_vector_store(self.store, embed_model=self.embed_model)

    def sync(self, documents: list[Document]) -> int:
        """Ingest only new or changed documents and remove deleted ones. Returns chunks written."""
        return len(self.pipeline.run(documents=documents))

    def count(self) -> int:
        return self.client.count(self.store.collection_name).count

    def search(self, query: str, role: str, k: int = 4) -> list[NodeWithScore]:
        """Hybrid search. The role filter runs inside Qdrant, so forbidden text is never returned."""
        acl = MetadataFilters(filters=[MetadataFilter(key="allowed_roles", value=role)])
        retriever = self.index.as_retriever(
            similarity_top_k=k, sparse_top_k=8, hybrid_top_k=k,
            vector_store_query_mode="hybrid", filters=acl, alpha=0.5,
        )
        return retriever.retrieve(query)


def overlap(query: str, text: str) -> float:
    """Share of the query's content words that appear in the text (used to grade evidence)."""
    q = set(tokens(query))
    return len(q & set(tokens(text))) / len(q) if q else 0.0
