"""
Load every PDF in insurance-docs/ that has a manifest entry (insurance-docs/_manifest/), split it into chunks, embed the chunks and store them in a local ChromaDB.
Run this once, and again whenever you add or change PDFs.

Usage:
    python ingest.py            # first time
    python ingest.py --rebuild  # delete the existing collection and build it again
"""

import json
import sys
from collections import Counter
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from insurers import INSURER_NAMES
from rag_app import CHROMA_DIR, COLLECTION, embeddings

DOCS_DIR = Path(__file__).parent / "insurance-docs"

MANIFEST_DIR = DOCS_DIR / "_manifest"


def load_manifest():
    """
    {filename: entry} from insurance-docs/_manifest/<insurer-slug>.json.
    Each entry says which insurer and product a PDF belongs to (insurer names must be in insurers.py).
    A PDF without a manifest entry is skipped, so no document is ever stored as "unknown insurer".
    """
    entries = {}
    for path in sorted(MANIFEST_DIR.glob("*.json")):
        for entry in json.loads(path.read_text()):
            if entry["insurer"] not in INSURER_NAMES:
                sys.exit(f"{path.name}: unknown insurer {entry['insurer']!r} (add it to insurers.py)")
            entries[entry["file"]] = entry
    return entries


def remove_repeated_lines(page_texts):
    """
    Drop header/footer lines that repeat across many pages of a document
    (e.g. "HDFC ERGO General Insurance ... IRDAI Reg. No. 146" on every page).
    Otherwise every chunk starts with the same boilerplate, and any question that
    mentions the insurer's name matches the boilerplate instead of the real content.

    Threshold is 15% of pages (min 5): the HDFC header wraps two different ways,
    one version on ~80% of pages and the other on ~20%, so "half the pages" misses one.
    """
    if len(page_texts) < 5:
        return page_texts
    counts = Counter(line.strip() for text in page_texts for line in set(text.splitlines()) if line.strip())
    threshold = max(5, 0.15 * len(page_texts))
    repeated = {line for line, n in counts.items() if n >= threshold}
    return ["\n".join(l for l in text.splitlines() if l.strip() not in repeated) for text in page_texts]


def load_chunks():
    """Read PDFs page by page, then split pages into ~1000-character chunks."""
    manifest = load_manifest()
    pages = []
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        entry = manifest.get(pdf.name)
        if entry is None:
            print(f"  skipped {pdf.name}: no manifest entry")
            continue
        insurer, product = entry["insurer"], entry["product"]
        texts = remove_repeated_lines([page.extract_text() or "" for page in PdfReader(pdf).pages])
        for number, text in enumerate(texts, start=1):
            if text.strip():
                pages.append(Document(
                    page_content=text,
                    metadata={"source": pdf.name, "page": number, "insurer": insurer, "product": product,
                              "doc_type": entry["doc_type"], "uin": entry.get("uin") or ""},
                ))
        print(f"  loaded {pdf.name}  →  {insurer} / {product}")

    if not pages:
        sys.exit(f"No readable PDFs found in {DOCS_DIR}.")

    # Overlap so a sentence cut at a chunk boundary still appears whole in one of the chunks
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)
    print(f"{len(pages)} pages → {len(chunks)} chunks")
    return chunks


def main():
    chunks = load_chunks()

    # Safety: never silently overwrite an existing collection
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        if "--rebuild" not in sys.argv:
            sys.exit(f"Collection '{COLLECTION}' already exists. Run with --rebuild to replace it.")
        client.delete_collection(COLLECTION)

    Chroma.from_documents(
        chunks,
        embeddings(),
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_DIR),
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB collection '{COLLECTION}' at {CHROMA_DIR}")


if __name__ == "__main__":
    main()
