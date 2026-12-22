"""
vector_store_research.py
Prepares the search data for the app from Manal's actual research dataset.

Run this file after research_data_clean.csv changes:
    python vector_store_research.py
It saves the embeddings in search_data.npz, so the app starts without
building them again. The app only builds them itself if that file is
missing or does not match the dataset.
"""

import hashlib
import json
import os

import chromadb
import numpy as np
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_FILE = "research_data_clean.csv"
SEARCH_FILE = "search_data.npz"
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION = "ontario_schools"


def data_fingerprint():
    """Identify the dataset and model, so an outdated search file is never used."""
    with open(DATA_FILE, "rb") as f:
        # Ignore Windows/Mac line-ending differences
        content = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(content + EMBEDDING_MODEL.encode()).hexdigest()


def build_search_data():
    """Split the school records and embed them with OpenAI (small cost)."""
    docs = CSVLoader(DATA_FILE, encoding="utf-8").load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = [chunk.page_content for chunk in splitter.split_documents(docs)]
    vectors = OpenAIEmbeddings(model=EMBEDDING_MODEL).embed_documents(texts)
    return texts, np.asarray(vectors, dtype=np.float32)


def save_search_data(texts, vectors):
    np.savez_compressed(
        SEARCH_FILE,
        fingerprint=np.array(data_fingerprint()),
        texts=np.frombuffer(json.dumps(texts).encode("utf-8"), dtype=np.uint8),
        vectors=vectors.astype(np.float16),  # half the size, same search results
    )


def read_search_data():
    """Return the saved search data, or None if it is missing or outdated."""
    if not os.path.exists(SEARCH_FILE):
        return None
    try:
        with np.load(SEARCH_FILE, allow_pickle=False) as saved:
            if str(saved["fingerprint"]) != data_fingerprint():
                return None
            texts = json.loads(saved["texts"].tobytes().decode("utf-8"))
            vectors = saved["vectors"].astype(np.float32)
    except Exception as error:  # damaged file: build again instead of failing
        print(f"Could not read {SEARCH_FILE}: {error}")
        return None
    return (texts, vectors) if len(texts) == len(vectors) else None


def load_vector_store():
    """Load the search data into an in-memory Chroma store."""
    texts, vectors = read_search_data() or build_search_data()
    client = chromadb.EphemeralClient()
    # Chroma's search is approximate: search widely so no close match is missed
    collection = client.get_or_create_collection(
        COLLECTION,
        metadata={"hnsw:construction_ef": 400, "hnsw:search_ef": 400},
    )
    for start in range(0, len(texts), 1000):
        end = min(start + 1000, len(texts))
        collection.upsert(
            ids=[str(i) for i in range(start, end)],
            documents=texts[start:end],
            embeddings=vectors[start:end],
        )
    return Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
    )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    print("🔢 Preparing the search data...")
    texts, vectors = build_search_data()
    save_search_data(texts, vectors)
    size = os.path.getsize(SEARCH_FILE) / 1e6
    print(f"✅ Saved {len(texts)} text chunks to {SEARCH_FILE} ({size:.1f} MB)")
