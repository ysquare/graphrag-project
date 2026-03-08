# Copyright (c) 2024
# Licensed under the MIT License

"""Milvus plugin for GraphRAG.

This module ensures Milvus is always registered with GraphRAG's vector store factory.

Usage:
    import milvus_plugin  # Import before any GraphRAG imports
    from graphrag.api.index import index
    # ... rest of your code
"""

from milvus_vector_store import MilvusVectorStore
from graphrag_vectors.vector_store_factory import register_vector_store

# Register Milvus immediately on import
try:
    register_vector_store(
        vector_store_type="milvus",
        vector_store_initializer=MilvusVectorStore,
        scope="persistent",
    )
    print("[OK] Milvus plugin loaded and vector store registered")
except Exception as e:
    print(f"[WARNING] Failed to register Milvus: {e}")
