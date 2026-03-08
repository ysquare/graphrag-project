# Copyright (c) 2024
# Licensed under the MIT License

"""Register Milvus vector store with GraphRAG.

This script registers the Milvus vector store implementation with GraphRAG's
vector store factory system, allowing it to be used via settings.yaml configuration.

Usage:
    python register_milvus.py

Or import and use in your code:
    from register_milvus import register_milvus_vector_store
    register_milvus_vector_store()
"""

from typing import Any

from graphrag_vectors.vector_store_factory import register_vector_store
from milvus_vector_store import MilvusVectorStore


def register_milvus_vector_store() -> None:
    """Register the Milvus vector store with GraphRAG.

    This enables using Milvus in settings.yaml with:
        vector_store:
            type: milvus
            db_uri: ./milvus.db
            # or for remote server:
            # db_uri: http://localhost:19530
    """
    register_vector_store(
        vector_store_type="milvus",
        vector_store_initializer=MilvusVectorStore,
        scope="persistent",  # Changed from "transient" to "persistent"
    )
    print("[OK] Milvus vector store registered with GraphRAG")


def create_milvus_vector_store(
    collection_name: str,
    uri: str = "./milvus.db",
    **kwargs: Any,
) -> MilvusVectorStore:
    """Create a Milvus vector store instance.

    Args:
        collection_name: Name of the Milvus collection
        uri: Connection URI
            - Local file: "./milvus.db" (uses Milvus Lite, no server needed)
            - Local server: "http://localhost:19530"
            - Remote server: "http://your-server:19530"
        **kwargs: Additional arguments passed to MilvusClient
            - token: Authentication token for Zilliz Cloud
            - user: Username for authentication
            - password: Password for authentication

    Returns:
        Configured MilvusVectorStore instance

    Examples:
        # Local file-based storage (easiest, no server needed)
        vdb = create_milvus_vector_store(
            collection_name="entities",
            uri="./milvus.db"
        )

        # Local Milvus server with GPU
        vdb = create_milvus_vector_store(
            collection_name="entities",
            uri="http://localhost:19530"
        )

        # Zilliz Cloud (managed Milvus)
        vdb = create_milvus_vector_store(
            collection_name="entities",
            uri="https://your-cluster.api.gcp-us-west1.zillizcloud.com",
            token="your_api_key"
        )
    """
    vdb = MilvusVectorStore(collection_name=collection_name)
    vdb.connect(uri=uri, **kwargs)
    return vdb


if __name__ == "__main__":
    register_milvus_vector_store()
