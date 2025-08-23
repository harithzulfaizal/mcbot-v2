import chromadb
from typing import List, Optional

class ChromaDB:
    def __init__(self):
        self.client = None
        self.collection = None

    async def async_init(self):
        """Initialize the async ChromaDB client."""
        
        self.client = await chromadb.AsyncHttpClient(
            host="localhost",
            port=1234,
            ssl=False
        )

    async def create_collection(self, name: str):
        """Create or get a collection with the given name."""
        
        if not self.client:
            raise RuntimeError("Client not initialized. Call async_init() first.")
        self.collection = await self.client.get_or_create_collection(name=name)

    async def add_documents(self, ids: List[str], documents: List[str]):
        """Add documents to the collection."""
        
        if not self.collection:
            raise ValueError("Collection not created. Call create_collection() first.")
        await self.collection.add(ids=ids, documents=documents)
        
    async def delete_documents(self, document_name: str):
        """Delete documents from the collection by their names."""
        
        if not self.collection:
            raise ValueError("Collection not created. Call create_collection() first.")
        await self.collection.delete(where={"filename": document_name})

    async def list_documents(self):
        """List all documents in the collection."""

        if not self.collection:
            raise ValueError("Collection not created. Call create_collection() first.")
        return await self.collection.get()
