<div align="center">

<img src="docs/images/wednesday-banner.jpg" alt="Wednesday Local-First Personal AI Assistant Banner" width="100%" />

<br />

# Wednesday — Local-First Personal AI Assistant

**Private, persistent, and security-hardened personal AI backend powered by Ollama, FastAPI, PostgreSQL + `pgvector`, and a deterministic tool permission engine.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector_768D-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Ollama Local](https://img.shields.io/badge/Ollama-127.0.0.1%3A11434-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Tests](https://img.shields.io/badge/Pytest-157%2F157_Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](#verification--metrics)

</div>

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Core Subsystems](#core-subsystems)
  - [1. Local LLM & Persona (`Modelfile`)](#1-local-llm--persona-modelfile)
  - [2. Long-Term Semantic Memory & Reconciliation](#2-long-term-semantic-memory--reconciliation)
  - [3. Deterministic Tool Permission Engine & Sandbox](#3-deterministic-tool-permission-engine--sandbox)
- [Database Schema (ER Diagram)](#database-schema-er-diagram)
- [Verification & Metrics](#verification--metrics)
- [API Reference](#api-reference)
- [Quickstart Setup](#quickstart-setup)
- [Project Structure](#project-structure)

---

## Overview

**Wednesday** is engineered from the ground up so that **conversations, long-term personal memories, embeddings, and local file actions never leave `127.0.0.1`**. Instead of trusting an LLM to self-police safety or memory hygiene, Wednesday separates **probabilistic language generation** from **deterministic Python security controls**:

- **100% Local Inference & Embeddings:** Runs `qwen3:4b-instruct` (custom `wednesday` persona via `Modelfile`) and `nomic-embed-text` (`768`-dimensional vectors) strictly on `http://127.0.0.1:11434`.
- **Self-Healing Semantic Memory:** Automatically extracts durable user facts in the background, filters out secrets (API keys, JWTs, passwords, OTPs, card numbers), and reconciles new facts against existing memories (`add`, `skip`, or `replace` with `superseded_by` lineage).
- **Non-LLM-Bypassable Tool Security:** Every tool call is evaluated by a pure Python permission matrix (`ALLOW`, `REQUIRE_APPROVAL`, `DENY`), gated by Bearer token auth (`hmac.compare_digest`), SHA-256 argument integrity hashes, 10-minute approval expiry, 15s execution timeouts, and an append-only redacted `audit_log`.
- **Hardened File Sandbox:** File tools (`create_note`, `delete_note`, `list_notes`) enforce strict filename regexes, path-traversal/symlink escape detection, Windows reserved device-name checks (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`9`, `LPT1`–`9`), and a `1 MB` size cap.

---

## System Architecture

<div align="center">
  <img src="docs/images/architecture_overview.png" alt="Wednesday Architecture and Security Control Plane" width="100%" />
</div>

### Request & Security Control Flows

```mermaid
flowchart LR
    Client["Client / Caller"] -->|"POST /chat"| ChatAPI["Chat Orchestrator"]
    Client -->|"Bearer API_TOKEN\n/tools/* & /approvals/*"| Auth["verify_api_token()\nhmac.compare_digest"]

    subgraph MemoryFlow["Semantic Memory & Chat Pipeline"]
        ChatAPI -->|"embed_query()\n>= 0.62, -0.10 margin"| PG[("PostgreSQL 16\n+ pgvector 768-D")]
        ChatAPI -->|"Last 20 msgs + Top-5 facts"| Ollama["Local Ollama\n127.0.0.1:11434"]
        ChatAPI -.->|"BackgroundTasks\nmsg >= 15 chars"| Extract["Memory Extractor\nSecret Regex Filter"]
        Extract -->|"0.55 - 0.97 sim"| Reconcile["LLM Reconciliation\nadd / skip / replace"]
        Reconcile --> PG
    end

    subgraph ToolFlow["Deterministic Tool Security Plane"]
        Auth -->|"origin = 'user'"| Decide["permissions.decide()\nKill Switch + Origin + Risk Tier"]
        Decide -->|"ALLOW"| Exec["Tool Executor\n15s Timeout"]
        Decide -->|"REQUIRE_APPROVAL"| Approval[("tool_approvals\nSHA-256 args_hash\n10m TTL")]
        Approval -->|"POST /approvals/{id}/approve"| Exec
        Exec --> Sandbox["Notes Sandbox\ndata/notes/ (<= 1 MB)"]
        Exec --> Audit[("audit_log\nAppend-Only & Redacted")]
        Decide -->|"DENY"| Audit
    end
```

### Tool Approval Lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI (/tools & /approvals)
    participant Engine as permissions.decide()
    participant DB as PostgreSQL (tool_approvals & audit_log)
    participant Sandbox as Notes Sandbox (data/notes/)

    User->>API: POST /tools/execute {tool_name, args} (Bearer Token)
    API->>API: Validate Pydantic schema & filename rules
    API->>Engine: decide(tool, validated_args, origin="user")
    alt Low Risk (get_current_time, list_notes)
        Engine-->>API: ALLOW
        API->>Sandbox: Execute with 15.0s timeout
        API->>DB: Append AuditLog (ALLOW)
        API-->>User: 200 OK {status: "executed", result}
    else Medium / High Risk (create_note, delete_note)
        Engine-->>API: REQUIRE_APPROVAL
        API->>DB: Insert ToolApproval (status="pending", args_hash, expires_at=+10m)
        API->>DB: Append AuditLog (REQUIRE_APPROVAL)
        API-->>User: 200 OK {status: "pending_approval", approval_id}
        User->>API: POST /approvals/{id}/approve
        API->>DB: Verify status=="pending", not expired, & args_hash matches
        API->>Sandbox: Execute with 15.0s timeout
        API->>DB: Update status="executed" & Append AuditLog
        API-->>User: 200 OK {status: "executed", result}
    end
```

---

## Core Subsystems

### 1. Local LLM & Persona (`Modelfile`)

Wednesday builds a dedicated local Ollama model (`wednesday`) on top of `qwen3:4b-instruct` with tuned inference parameters and strict anti-hallucination principles:

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| Base Model | `qwen3:4b-instruct` | Fast local reasoning, extraction & chat |
| Embedding Model | `nomic-embed-text` (`768-D`) | Asymmetric `search_document:` / `search_query:` embeddings |
| `num_ctx` | `8192` | Context window supporting 20 history turns + injected memories |
| `temperature` / `top_p` | `0.6` / `0.8` | Balanced analytical precision and natural tone |
| `repeat_penalty` | `1.1` | Reduces conversational repetition |
| `host` | `http://127.0.0.1:11434` | Loopback-only binding for local privacy |

---

### 2. Long-Term Semantic Memory & Reconciliation

Every user message of at least `15` characters triggers a non-blocking background task (`run_background_memory_extraction`) that extracts up to `3` durable facts (`personal`, `preference`, `project`, `hardware`, `work`, `relationship`, `goal`, `other`):

1. **Secret Redaction Guard (`SECRET_PATTERNS`):** Automatically drops facts containing OpenAI/GitHub/AWS tokens, JWTs, `password`/`api_key` assignments, OTPs, credit card patterns, or high-entropy base64 strings before storage.
2. **Deduplication & Reconciliation (`memory_store.py`):**
   - Cosine similarity `>= 0.97` (`EXACT_DUPLICATE_THRESHOLD`) or identical normalized text → **Auto-skip** (no LLM call).
   - Cosine similarity `0.55 – 0.97` (`RECONCILE_THRESHOLD`) → **LLM Reconciliation** chooses `add`, `skip`, or `replace` (linking old memory's `superseded_by` to the new memory UUID).
   - **Additive-Cue Guard:** Phrases containing `"also"`, `"too"`, `"as well"`, `"in addition"`, or `"sometimes"` automatically prevent destructive overwrites and preserve both facts.
3. **Relative Score Retrieval (`chat.py`):**
   - Queries active memories (`superseded_by IS NULL`) above `SIMILARITY_THRESHOLD = 0.62`, fetches top `5`, and keeps only matches within `RELATIVE_MARGIN = 0.10` of the top candidate's score—preventing weak, off-topic memories from polluting prompts.
   - Injected memories are wrapped with an untrusted-data boundary header (`INJECTED_MEMORIES_HEADER`) and are never persisted into chat `messages`.

---

### 3. Deterministic Tool Permission Engine & Sandbox

Defined in `backend/app/core/permissions.py`, `decide()` is pure Python code—prompt injections or LLM outputs can **never** alter risk tiers or bypass approvals:

| Tool Name | Risk Tier | Flags | `origin = "user"` | `origin = "model"` | `origin = "external_content"` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `get_current_time` | `low` | — | `ALLOW` | `ALLOW` | `ALLOW` |
| `list_notes` | `low` | — | `ALLOW` | `ALLOW` | `ALLOW` |
| `create_note` | `medium` | — | `REQUIRE_APPROVAL` *(configurable)* | `REQUIRE_APPROVAL` *(configurable)* | `REQUIRE_APPROVAL` *(locked)* |
| `delete_note` | `high` | `irreversible` | `REQUIRE_APPROVAL` *(locked)* | `REQUIRE_APPROVAL` *(locked)* | `REQUIRE_APPROVAL` *(locked)* |

> **Fail-Closed Controls:** Setting `TOOLS_ENABLED=false` forces `DENY` across all tiers. Leaving `API_TOKEN` unset locks all `/tools`, `/approvals`, and `/audit-log` endpoints with HTTP `500`.

---

## Database Schema (ER Diagram)

```mermaid
erDiagram
    conversations ||--o{ messages : "has"
    conversations ||--o{ memories : "source_conversation_id"
    conversations ||--o{ tool_approvals : "optional context"
    conversations ||--o{ audit_log : "optional context"
    memories ||--o| memories : "superseded_by"
    tool_approvals ||--o{ audit_log : "approval_id"

    conversations {
        uuid id PK
        string title
        timestamptz created_at
        timestamptz updated_at
    }
    messages {
        uuid id PK
        uuid conversation_id FK
        string role
        text content
        timestamptz created_at
    }
    memories {
        uuid id PK
        string category
        text content
        int importance
        string source
        vector_768 embedding
        uuid superseded_by FK
        uuid source_conversation_id FK
    }
    tool_approvals {
        uuid id PK
        string tool_name
        json args
        string_64 args_hash
        string origin
        string status
        timestamptz expires_at
    }
    audit_log {
        uuid id PK
        timestamptz timestamp
        string tool_name
        string risk_tier
        string decision
        string_500 args_summary
        string_500 result_summary
        uuid approval_id FK
    }
```

---

## Verification & Metrics

<div align="center">
  <img src="docs/images/test_and_thresholds.png" alt="Wednesday 157 Passing Tests Breakdown and Memory Thresholds" width="100%" />
</div>

All **157 automated tests** pass (`pytest -q`: `157 passed in 1.81s`), covering path-traversal/Windows-device-name sandbox fuzzing, secret redaction, additive-cue reconciliation guards, approval expiration & SHA-256 tamper rejection, fail-closed Bearer auth, and real PostgreSQL integration flows.

| Test Category | Suites | Passing Tests | Focus Areas |
| :--- | :--- | :---: | :--- |
| **Security & File Sandbox** | `test_sandbox.py`, `test_tools_api_auth.py` | **87** | Traversal (`..`, `/`, `\`, `:`, `\x00`), `CON`/`NUL`/`COM1` device names, 1 MB cap, fail-closed Bearer auth |
| **Memory & Embeddings** | `test_memory_extractor.py`, `test_memory_store.py`, `test_memory_api.py`, `test_retrieval.py`, `test_embeddings.py` | **41** | Secret filtering, `0.55`/`0.97` thresholds, `0.62`/`0.10` retrieval cutoff, CRUD & vector search |
| **Permissions, Approvals & Audit** | `test_tool_approvals.py`, `test_permissions.py`, `test_audit_log.py`, `test_tool_expiry.py` | **24** | Risk matrix, kill switch, SHA-256 tamper detection, 10-min TTL expiry, append-only redacted logs |
| **End-to-End Integration** | `test_chat_integration.py`, `test_memory_reconciliation_integration.py`, `test_tools_integration.py` | **5** | Live DB lifecycle, chat memory injection, background extraction & replacement |

> Additional reconciliation evaluation benchmarks are available in [`scripts/eval_reconcile.py`](scripts/eval_reconcile.py).

---

## API Reference

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | Public | Service health check (`{"status": "online", "assistant": "Wednesday"}`) |
| `POST` | `/chat` | Public | Send message, inject top-5 memories, persist turn, trigger background extraction |
| `GET` | `/conversations` | Public | List conversations ordered by recent activity |
| `POST` | `/memories` | Public | Create a memory entry with 768-D vector embedding |
| `GET` | `/memories` | Public | List memories (filter by `category`, `include_superseded`) |
| `GET` / `PATCH` / `DELETE` | `/memories/{memory_id}` | Public | Inspect, update (auto re-embeds on content change), or delete a memory |
| `POST` | `/memories/search` | Public | Cosine-similarity semantic search over active memories |
| `GET` | `/tools` | `Bearer` | List registered tools, risk tiers, flags, and JSON arg schemas |
| `POST` | `/tools/execute` | `Bearer` | Execute low-risk tool or create a pending approval request |
| `GET` | `/approvals` & `/approvals/{id}` | `Bearer` | List/inspect approval requests (auto-expires stale requests) |
| `POST` | `/approvals/{id}/approve` \| `deny` \| `cancel` | `Bearer` | Resolve a pending approval (verifies expiry & SHA-256 `args_hash`) |
| `GET` | `/audit-log` | `Bearer` | Query append-only redacted audit trail (no update/delete routes exist) |

---

## Quickstart Setup

### Prerequisites
- **Python 3.11+**
- **PostgreSQL 16** with the **`pgvector`** extension enabled
- **Ollama** running locally on `http://127.0.0.1:11434`

### 1. Clone & Install Dependencies

```bash
git clone <your-repo-url>
cd Wednesday
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Generate a strong `API_TOKEN` and update `.env`:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

```env
DB_USER=wednesday_app
DB_PASSWORD=your_database_password_here
DB_HOST=127.0.0.1
DB_PORT=5432
DB_NAME=wednesday

API_TOKEN=your_generated_64_char_hex_token
TOOLS_ENABLED=true
```

### 3. Prepare Local Ollama Models

```bash
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text
ollama create wednesday -f Modelfile
```

### 4. Run Database Migrations

```bash
alembic upgrade head
```

### 5. Start the Server & Run Tests

```bash
# Start FastAPI backend
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Run full test suite (157 tests)
pytest -v
```

---

## Project Structure

```text
Wednesday/
├── Modelfile                          # Custom Ollama persona & hyperparameters (qwen3:4b-instruct)
├── .env.example                       # Environment configuration template
├── alembic.ini                        # Alembic migration config
├── pytest.ini                         # Async pytest configuration
├── requirements.txt                   # FastAPI, SQLAlchemy, pgvector, Ollama, pytest
├── docs/
│   └── images/
│       ├── wednesday-banner.jpg       # README hero banner
│       ├── architecture_overview.png  # System & security control-plane diagram
│       └── test_and_thresholds.png    # 157-test suite breakdown & memory threshold graph
├── scripts/
│   └── eval_reconcile.py              # Reconciliation evaluation harness
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app entrypoint & router mounting
│   │   ├── api/                       # /chat, /conversations, /memories, /tools, /approvals, /audit-log
│   │   ├── core/
│   │   │   ├── database.py            # Async SQLAlchemy engine & session factory
│   │   │   ├── llm.py                 # Loopback Ollama AsyncClient
│   │   │   ├── embeddings.py          # nomic-embed-text 768-D embeddings
│   │   │   ├── memory_extractor.py    # Fact extraction & SECRET_PATTERNS filter
│   │   │   ├── memory_store.py        # Deduplication, additive-cue guard & reconciliation
│   │   │   ├── permissions.py         # Deterministic non-LLM-bypassable permission matrix
│   │   │   └── tools/                 # Registry, sandboxed demo tools, & audited executor
│   │   └── models/                    # Conversation, Message, Memory, ToolApproval, AuditLog
│   └── migrations/                    # Alembic versioned database migrations
└── tests/                             # 157 unit & integration tests across 14 suites
```
