# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Milvus vector storage implementation for GraphRAG.

Based on PR #376: https://github.com/microsoft/graphrag/pull/376
"""

from typing import Any

from graphrag_vectors.vector_store import VectorStore, VectorStoreDocument
from graphrag_vectors.vector_store_config import VectorStoreConfig
from pymilvus import DataType, MilvusException, MilvusClient


class MilvusVectorStore(VectorStore):
    """Milvus vector storage implementation.

    Supports both local file-based storage (Milvus Lite) and remote Milvus servers.
    GPU acceleration is available when using a Milvus server with GPU support.

    Examples:
        # Local file-based storage (Milvus Lite)
        vdb = MilvusVectorStore(collection_name="entities")
        vdb.connect(uri="./milvus.db")

        # Remote Milvus server
        vdb = MilvusVectorStore(collection_name="entities")
        vdb.connect(uri="http://localhost:19530")
    """

    def __init__(
        self,
        collection_name: str = "default",
        **kwargs,
    ) -> None:
        """Initialize the Milvus vector store.

        Args:
            collection_name: Name of the Milvus collection
            **kwargs: Additional configuration options passed to VectorStore base class
        """
        # Remove index_name from kwargs to avoid duplicate keyword argument error
        # Use collection_name from kwargs if provided (for factory compatibility)
        collection_name = kwargs.pop('collection_name', collection_name)
        kwargs.pop('index_name', None)

        # Initialize base class with collection_name as index_name
        super().__init__(
            index_name=collection_name,
            **kwargs,
        )
        self.collection_name = collection_name
        self.db_connection: MilvusClient | None = None
        self._milvus_id_field = "id"  # Milvus requires this field name
        self._milvus_text_field = "text"
        self._milvus_vector_field = "vector"

    def connect(self, **kwargs: Any) -> Any:
        """Connect to the Milvus vector database.

        Args:
            **kwargs: Connection arguments passed to MilvusClient
                - uri: Connection URI
                    - Local file: "./milvus.db" (uses Milvus Lite)
                    - Remote server: "http://localhost:19530"
                - token: Optional authentication token for Zilliz Cloud
                - user: Optional username
                - password: Optional password

        Returns:
            The MilvusClient connection object
        """
        self.db_connection = MilvusClient(**kwargs)
        return self.db_connection

    def create_index(self) -> None:
        """Create the index (collection) in Milvus.

        Note: In Milvus, the collection is created during load_documents,
        so this method checks if the collection exists.
        """
        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        # Collections are created automatically in load_documents
        # This method is for compatibility with the base class
        pass

    def load_documents(
        self,
        documents: list[VectorStoreDocument],
    ) -> None:
        """Load documents into the vector store.

        Args:
            documents: List of VectorStoreDocument objects to load
        """
        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        if not documents:
            return

        collection_exists = self.db_connection.has_collection(self.collection_name)

        # Prepare documents with timestamps
        for doc in documents:
            self._prepare_document(doc)

        if not collection_exists:
            # Determine vector dimension from first document
            first_doc = documents[0]
            if first_doc.vector is None:
                msg = "Documents must have a 'vector' attribute"
                raise ValueError(msg)

            if not isinstance(first_doc.vector, list):
                msg = f"Vector must be a list, got {type(first_doc.vector)}"
                raise ValueError(msg)

            dimension = len(first_doc.vector)

            # Create schema
            schema = self.db_connection.create_schema(
                auto_id=False,
                enable_dynamic_field=True,
            )

            # Determine ID field type
            if isinstance(first_doc.id, str):
                id_field_type = DataType.VARCHAR
            else:
                id_field_type = DataType.INT64

            # Add fields to schema
            schema.add_field(
                field_name=self._milvus_id_field,
                datatype=id_field_type,
                max_length=65535,
                is_primary=True,
            )
            schema.add_field(
                field_name=self._milvus_text_field,
                datatype=DataType.VARCHAR,
                max_length=65535,
            )
            schema.add_field(
                field_name=self._milvus_vector_field,
                datatype=DataType.FLOAT_VECTOR,
                dim=dimension,
            )

            # Add timestamp fields
            schema.add_field(
                field_name=self.create_date_field,
                datatype=DataType.VARCHAR,
                max_length=100,
            )
            schema.add_field(
                field_name=self.update_date_field,
                datatype=DataType.VARCHAR,
                max_length=100,
            )

            # Create index
            index_params = self.db_connection.prepare_index_params()
            index_params.add_index(
                field_name=self._milvus_vector_field,
                index_name=self._milvus_vector_field,
                index_type="AUTOINDEX",  # Automatically chooses best index (HNSW for GPU)
                metric_type="IP",  # Inner Product for cosine similarity
            )

            # Create collection
            self.db_connection.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
                consistency_level="Strong",
            )

        # Prepare data for insertion
        data = []
        for document in documents:
            if document.vector is None:
                continue

            # Get text from document attribute or data dictionary
            text_content = ""
            if hasattr(document, 'text'):
                text_content = document.text or ""
            elif document.data and 'text' in document.data:
                text_content = document.data.get('text', '')

            entity_data = {
                self._milvus_id_field: document.id,
                self._milvus_text_field: text_content,
                self._milvus_vector_field: document.vector,
                self.create_date_field: document.create_date or "",
                self.update_date_field: document.update_date or "",
            }

            # Add additional data fields (excluding text to avoid duplicate)
            if document.data:
                for key, value in document.data.items():
                    if key != 'text':  # Don't duplicate text field
                        entity_data[key] = value

            data.append(entity_data)

        # Insert data
        if data:
            self.db_connection.insert(
                collection_name=self.collection_name,
                data=data,
            )
            # Flush to ensure data is persisted
            self.db_connection.flush(collection_name=self.collection_name)

    def similarity_search_by_vector(
        self,
        query_embedding: list[float],
        k: int = 10,
        select: list[str] | None = None,
        filters: Any = None,
        include_vectors: bool = True,
    ) -> list[Any]:
        """Perform a vector-based similarity search.

        Args:
            query_embedding: The query vector to search with
            k: Number of results to return
            select: Fields to include in results (not used in Milvus)
            filters: Filter expression (not implemented yet)
            include_vectors: Whether to include vectors in results

        Returns:
            List of VectorStoreSearchResult objects
        """
        from graphrag_vectors.vector_store import VectorStoreSearchResult

        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        if not self.db_connection.has_collection(self.collection_name):
            return []

        # Perform search
        search_res = self.db_connection.search(
            collection_name=self.collection_name,
            anns_field=self._milvus_vector_field,
            data=[query_embedding],
            limit=k,
            output_fields=["*"],
        )[0]

        # Convert results to VectorStoreSearchResult
        final_results = []
        for res in search_res:
            # Extract entity data
            res_entity: dict = res["entity"]

            # Pop standard fields
            doc_id = res_entity.pop(self._milvus_id_field)
            text = res_entity.pop(self._milvus_text_field, "")
            vector = res_entity.pop(self._milvus_vector_field, None) if include_vectors else None
            create_date = res_entity.pop(self.create_date_field, None)
            update_date = res_entity.pop(self.update_date_field, None)

            # Create result document
            result_doc = VectorStoreDocument(
                id=doc_id,
                text=text,
                vector=vector,
                data=res_entity,
                create_date=create_date,
                update_date=update_date,
            )

            # Create search result
            search_result = VectorStoreSearchResult(
                document=result_doc,
                score=res["distance"],
            )

            final_results.append(search_result)

        return final_results

    def search_by_id(
        self,
        id: str | int,
        select: list[str] | None = None,
        include_vectors: bool = True,
    ) -> VectorStoreDocument:
        """Search for a document by id.

        Args:
            id: The document id to search for
            select: Fields to include (not used)
            include_vectors: Whether to include vector

        Returns:
            VectorStoreDocument if found

        Raises:
            ValueError: If document not found
        """
        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        if not self.db_connection.has_collection(self.collection_name):
            msg = f"Collection {self.collection_name} does not exist"
            raise ValueError(msg)

        # Query by id
        results = self.db_connection.query(
            collection_name=self.collection_name,
            filter=f'{self._milvus_id_field} == "{id}"',
            output_fields=["*"],
        )

        if not results:
            msg = f"Document with id {id} not found"
            raise ValueError(msg)

        # Extract first result
        result = results[0]

        # Get vector if requested
        vector = result.pop(self._milvus_vector_field, None) if include_vectors else None
        text = result.pop(self._milvus_text_field, "")
        doc_id = result.pop(self._milvus_id_field)
        create_date = result.pop(self.create_date_field, None)
        update_date = result.pop(self.update_date_field, None)

        return VectorStoreDocument(
            id=doc_id,
            text=text,
            vector=vector,
            data=result,
            create_date=create_date,
            update_date=update_date,
        )

    def count(self) -> int:
        """Return the total number of documents in the store.

        Returns:
            Number of documents in the collection
        """
        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        if not self.db_connection.has_collection(self.collection_name):
            return 0

        try:
            stats = self.db_connection.get_collection_stats(self.collection_name)
            return int(stats.get("row_count", 0))
        except MilvusException:
            return 0

    def remove(self, ids: list[str | int]) -> None:
        """Remove documents by id.

        Args:
            ids: List of document ids to remove
        """
        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        if not self.db_connection.has_collection(self.collection_name):
            return

        # Build filter expression for ids
        if isinstance(ids[0], str):
            id_filter = " or ".join([f'{self._milvus_id_field} == "{id}"' for id in ids])
        else:
            id_filter = " or ".join([f'{self._milvus_id_field} == {id}' for id in ids])

        self.db_connection.delete(
            collection_name=self.collection_name,
            filter=id_filter,
        )

    def update(self, document: VectorStoreDocument) -> None:
        """Update a document in the store.

        Args:
            document: The document to update
        """
        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        if not self.db_connection.has_collection(self.collection_name):
            msg = f"Collection {self.collection_name} does not exist"
            raise ValueError(msg)

        # Prepare update with timestamp
        self._prepare_update(document)

        # Get text from document attribute or data dictionary
        text_content = ""
        if hasattr(document, 'text'):
            text_content = document.text or ""
        elif document.data and 'text' in document.data:
            text_content = document.data.get('text', '')

        # Build update data
        update_data = {
            self._milvus_text_field: text_content,
            self.update_date_field: document.update_date or "",
        }

        if document.vector is not None:
            update_data[self._milvus_vector_field] = document.vector

        # Add additional data fields
        if document.data:
            update_data.update(document.data)

        # Update in Milvus
        self.db_connection.update(
            collection_name=self.collection_name,
            filter=f'{self._milvus_id_field} == "{document.id}"',
            data=update_data,
        )

    def delete_collection(self) -> None:
        """Delete the entire collection."""
        if self.db_connection is None:
            msg = "db_connection not set. Call connect() first."
            raise RuntimeError(msg)

        if self.db_connection.has_collection(self.collection_name):
            self.db_connection.drop_collection(self.collection_name)

    def collection_exists(self) -> bool:
        """Check if the collection exists.

        Returns:
            True if collection exists
        """
        if self.db_connection is None:
            return False
        return self.db_connection.has_collection(self.collection_name)
