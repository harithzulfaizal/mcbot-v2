import asyncio
import pytest
from chroma import ChromaDB

@pytest.mark.asyncio
async def test_create_collection():
    db = ChromaDB()
    await db.async_init()
    await db.create_collection(name="test_collection")
    assert db.collection is not None

@pytest.mark.asyncio
async def test_add_documents():
    db = ChromaDB()
    await db.async_init()
    await db.create_collection(name="test_collection")
    await db.add_documents(ids=["a1"], documents=["Hello world"])

if __name__ == "__main__":
    asyncio.run(test_create_collection())
    asyncio.run(test_add_documents())
