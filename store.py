"""
Shared pieces for the vector database: where it lives, how to open it, and how to label chunks.

Used by ingest.py (builds it), build_claim_index.py (adds the claim cases) and agent_app.py (searches it).
"""

from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

COLLECTION = "insurance_policies"  # name of the collection inside ChromaDB
CHROMA_DIR = HERE / "chroma_db"    # ChromaDB stores everything in this local folder


def embeddings():
    return OpenAIEmbeddings(model="text-embedding-3-small")


def open_store():
    """Open the local ChromaDB collection that ingest.py filled."""
    return Chroma(collection_name=COLLECTION, embedding_function=embeddings(), persist_directory=str(CHROMA_DIR))


def format_docs(docs):
    """Turn retrieved chunks into one text block, each labelled with insurer, product, file + page."""
    return "\n\n".join(
        f"[{d.metadata.get('insurer')} – {d.metadata.get('product')} | "
        f"{d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )
