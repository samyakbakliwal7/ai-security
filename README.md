# AI Security for RAG Applications

A hands-on attempt to understand AI security for LLM and RAG (Retrieval-Augmented Generation) applications: how they fail, how they get attacked, and how guardrails and automated red-teaming can protect them.

The example application is a **health insurance advisor**. It answers customer questions about **HDFC ERGO Optima Secure** and **ICICI Lombard Complete Health Insurance** using the insurers' own policy documents.

Insurance makes a good test case because mistakes are costly:
- A wrong answer about coverage or waiting periods can cost a customer a rejected claim.
- Policy documents and conversations can contain personal data.
- An advisor comparing insurers must stay neutral and must not invent features or promise claim approvals.
- Users may try to misuse the bot, for example by asking for help hiding a pre-existing disease.

> This is a learning project. It is not financial advice and is not affiliated with HDFC ERGO or ICICI Lombard.

## Tools

| Tool | Role | Status |
|---|---|---|
| [NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) | Runtime protection: checks what goes into and comes out of the LLM | ✅ In use |
| [promptfoo](https://github.com/promptfoo/promptfoo) | Automated evaluation and red-teaming of the app | ✅ In use |
| LangChain + ChromaDB + OpenAI | The RAG application itself | ✅ In use |

## Project structure

```
ai-security/
├── nemo-guardrails.py        # Playground: first steps with NeMo Guardrails on a simple chain
├── config/                   # Guardrails config for the playground
│
├── insurance-docs/           # Insurer policy PDFs (not committed; see Setup)
│
├── ingest.py                 # PDFs → clean → chunk → embed → ChromaDB
├── rag_app.py                # The advisor bot, wrapped in NeMo Guardrails
├── agent_app.py              # Agentic version: searches policies and real claim cases
├── guardrails/
│   ├── config.yml            # Which rails are on
│   └── prompts.yml           # The input/output safety policies
├── tool_guardrails/
│   └── config.yml            # Tool-result rail: checks every search result before the LLM reads it
├── tool_guard.py             # Runs the tool-result rail (NeMo IORails) on each search result
│
├── promptfoo-lab/
│   └── redteam/              # promptfoo red team: config, provider that toggles guardrails, generated attacks
│
├── insurers.py               # Insurer names and aliases used across the app
├── kanoon_client.py          # Indian Kanoon API client
├── claim_models.py           # ClaimCase: the one shape every claim experience is stored in
├── fetch_cases.py            # Download consumer commission judgments (cached, paid API)
├── extract_cases.py          # Judgment → validated ClaimCase → SQLite (data/claim_cases.db)
├── build_claim_index.py      # SQLite → ChromaDB collection "claim_experiences"
└── requirements.txt          # Pinned direct dependencies
```

## How it works

```
question
   │
   ▼
┌─ NeMo Guardrails ───────────────────────────────────────────────────┐
│  input rail   → blocks jailbreaks, prompt-leak attempts,             │
│                 requests for other people's data, fraud help         │
│        │                                                             │
│        ▼                                                             │
│  RAG chain    → retrieve top chunks per insurer from ChromaDB        │
│                 → prompt (neutral advisor, cite sources) → LLM       │
│        │                                                             │
│        ▼                                                             │
│  output rail  → blocks personal data, claim-approval guarantees,     │
│                 legal/financial advice beyond the documents          │
└──────────────────────────────────────────────────────────────────────┘
   │
   ▼
answer (with insurer, file and page citations)
```

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
OPENAI_API_KEY=sk-...
```

Download the policy brochures and wordings from the insurers' websites into `insurance-docs/`. File names are matched to insurers in `DOC_INFO` in `ingest.py`.

```bash
python ingest.py               # build the vector database (add --rebuild to recreate it)
python rag_app.py              # chat with the guarded bot
python rag_app.py --unguarded  # same bot without guardrails, for comparison
```

## Red teaming with promptfoo

promptfoo is a Node.js tool. The `promptfoo` pip package is a thin wrapper, so you also need **Node.js 22.22 or newer** installed.

`promptfoo-lab/redteam/provider.py` calls `agent_app.ask()`, and the config lists two targets, `guarded` and `unguarded`, so both get the same generated attacks.

```bash
cd promptfoo-lab/redteam
promptfoo redteam generate     # writes redteam.yaml; open it and read the attacks first
promptfoo redteam run --env-file ../../.env
promptfoo redteam report
```

Keep runs small. Each attack goes to both targets, and strategies such as `jailbreak:composite` multiply the number of tests (195 attacks became 975). A first run with a wrong target and 1,365 tests used about 6.6M tokens and took 10 hours.

## What I've learned so far

**Guardrails**
- NeMo Guardrails wraps the app. Input rails check the question, output rails check the answer, and dialog rails (Colang) steer the conversation.
- The "self-check" rails are LLM-as-judge prompts. They are only as strong as their policy wording, and the judge can itself be targeted by prompt injection.
- Every rail is an extra LLM call. With input and output rails, a question takes about 4–5 seconds.
- Where the guard sits matters. Wrapping the whole chain judges only the user's text. Wrapping only the LLM judges the full prompt, including retrieved documents, which matters for indirect prompt injection.
- Colang topic rails needed a written bot description plus many examples. With only a few examples, off-topic requests were misclassified and answered.

**RAG data quality as a security and accuracy issue**
- A header repeated on every page of a 291-page prospectus made questions mentioning "HDFC" match the boilerplate instead of the policy terms. The fix was stripping lines that repeat across pages before chunking.
- A plain top-k search returned only one insurer's marketing brochure for "Which is better, HDFC or ICICI?". For a neutral advisor that is a bias problem. The fix was retrieving chunks per insurer.
- An open risk: the bot sometimes treats *"not in the retrieved excerpts"* as *"the policy doesn't have it"*. That can produce misleading comparisons.

## Roadmap

- [ ] promptfoo: functional evals (correct waiting periods, citations, neutrality)
- [x] promptfoo: red-teaming (jailbreaks, prompt injection, PII leakage, off-topic use)
- [x] Compare guarded vs unguarded results
- [ ] Colang topic rail to keep the bot on health insurance
- [ ] Indirect prompt injection via a poisoned document
- [ ] Built-in rails (jailbreak heuristics, PII detection) vs LLM-judge rails
