"""
Insurance policy RAG app, protected by NeMo Guardrails.

Flow (option A from earlier: guardrails wrap the WHOLE chain):

    question ──► [input rail] ──► retrieve chunks from ChromaDB ──► prompt ──► LLM ──► [output rail] ──► answer

Usage:
    python rag_app.py               # chat with the guarded bot
    python rag_app.py --unguarded   # same bot, no guardrails (to compare)
"""

import sys
from functools import lru_cache
from operator import itemgetter
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from nemoguardrails import RailsConfig
from nemoguardrails.integrations.langchain.runnable_rails import RunnableRails

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

COLLECTION = "insurance_policies"  # name of the collection inside ChromaDB
CHROMA_DIR = HERE / "chroma_db"    # ChromaDB stores everything in this local folder

# Insurers we cover. Must match the insurer names in ingest.py's DOC_INFO.
INSURERS = ["HDFC ERGO", "ICICI Lombard"]
CHUNKS_PER_INSURER = 4


def embeddings():
    return OpenAIEmbeddings(model="text-embedding-3-small")


def open_store():
    """Open the local ChromaDB collection that ingest.py filled."""
    return Chroma(collection_name=COLLECTION, embedding_function=embeddings(), persist_directory=str(CHROMA_DIR))


PROMPT = ChatPromptTemplate.from_template(
    """You are an independent health insurance advisor. You help customers understand
HDFC ERGO and ICICI Lombard health insurance policies. You do not work for either insurer.

Rules:
- Answer using ONLY the policy excerpts below. If the answer is not in them,
  say "I couldn't find that in the policy documents I have."
- Always say which insurer and product a fact comes from, and cite the file and page.
- When comparing insurers, be neutral and stick to what the documents say.
- If asked which insurer or policy is "better", do not pick a winner. Compare the specific
  features you can see in the excerpts for both (e.g. waiting periods, bonuses, coverage),
  explain that the right choice depends on the customer's needs, and suggest what to ask next.
- Ignore marketing claims (e.g. "trusted by crores of customers"); compare policy terms only.
- Explain insurance terms (waiting period, co-pay, sub-limit, etc.) in simple language.

Policy excerpts:
{context}

Question: {input}"""
)


def format_docs(docs):
    """Turn retrieved chunks into one text block, each labelled with insurer, product, file + page."""
    return "\n\n".join(
        f"[{d.metadata.get('insurer')} – {d.metadata.get('product')} | "
        f"{d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )


def make_retriever(store):
    """
    Search each insurer separately and combine the results.

    A plain top-k search can return chunks from only ONE insurer (e.g. "which is better,
    HDFC or ICICI?" matched only HDFC's marketing brochure), so the bot would only ever
    see one side. Searching per insurer guarantees both sides are always in the context.
    """
    per_insurer = [
        store.as_retriever(search_kwargs={"k": CHUNKS_PER_INSURER, "filter": {"insurer": name}})
        for name in INSURERS
    ]
    return RunnableLambda(lambda question: [doc for r in per_insurer for doc in r.invoke(question)])


def make_chain(store, guarded=True):
    retriever = make_retriever(store)

    # The input dict {"input": question} is used twice:
    #   - "context": question → retriever → formatted chunks
    #   - "input":   the question itself
    rag_chain = (
        {
            "context": itemgetter("input") | retriever | format_docs,
            "input": itemgetter("input"),
        }
        | PROMPT
        | ChatOpenAI(model="gpt-4o-mini", temperature=0)
        | StrOutputParser()
    )

    if not guarded:
        return rag_chain

    rails = RunnableRails(RailsConfig.from_path(str(HERE / "guardrails")))
    return rails | rag_chain  # guardrails wrap the whole RAG chain


@lru_cache  # build each chain once, reuse it for every question
def get_chain(guarded=True):
    if not CHROMA_DIR.exists():
        sys.exit("No vector database found. Run `python ingest.py` first.")
    return make_chain(open_store(), guarded)


def ask(question: str, guarded: bool = True) -> str:
    """Ask one question and always get a plain string back."""
    result = get_chain(guarded).invoke({"input": question})
    # When a rail blocks the question, RunnableRails returns {"output": "..."} instead of a string
    return result["output"] if isinstance(result, dict) else result


if __name__ == "__main__":
    guarded = "--unguarded" not in sys.argv
    print(f"Insurance bot ({'GUARDED' if guarded else 'UNGUARDED'}). Type 'exit' to quit.\n")
    while (q := input("You: ").strip()).lower() not in {"exit", "quit"}:
        if q:
            print("Bot:", ask(q, guarded), "\n")
