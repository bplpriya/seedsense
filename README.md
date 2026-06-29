# 🌾 SeedSense — RAG-Powered Agricultural Assistant

> Conversational AI assistant for seed distributors and farmers in Andhra Pradesh, built with Retrieval-Augmented Generation (RAG) using FAISS vector search and and Llama-3.1-8B-Instruct via Groq.

## Motivation

Seed distributors and farmers in Andhra Pradesh navigate complex decisions every season — which variety to plant, when to sow, how much seed to stock, what diseases to watch for. This knowledge exists in variety guides, seasonal calendars, and distributor manuals — but it's scattered and inaccessible to most farmers in the field.

SeedSense puts all of that knowledge into a conversational interface. Ask it anything about NO.5 Seeds or Bejo Seeds varieties, planting seasons, pricing, crop management, or district-wise demand — and it retrieves the most relevant information and generates a precise, actionable answer.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      SeedSense RAG System                    │
├──────────────────┬──────────────────┬───────────────────────┤
│   Knowledge Base │   Vector Store   │     LLM Generation    │
│                  │                  │                       │
│  15 curated docs │  FAISS IndexFlatIP│ Llama-3.1-8B-Instruct│
│  Seed varieties  │  all-MiniLM-L6-v2│  via HuggingFace API  │
│  Seasonal guides │  cosine similarity│  Groq provider      │
│  District maps   │  top-k retrieval │  temperature=0.3      │
│  Pricing guides  │                  │                       │
└──────────────────┴──────────────────┴───────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              │         FastAPI Backend        │
              │      REST API  ·  /query       │
              └───────────────┬───────────────┘
                              │
              ┌───────────────┴───────────────┐
              │       Streamlit Frontend       │
              │   Chat UI  ·  Source badges    │
              └───────────────────────────────┘
```

## Key Features

- **15 curated knowledge documents** covering 12 seed SKUs, seasonal calendars, district guides, storage guidelines, and common farmer Q&A
- **FAISS vector search** with cosine similarity for fast, accurate document retrieval
- **Sentence transformer embeddings** (all-MiniLM-L6-v2) for semantic understanding
- **Llama-3.1-8B-Instruct** via HuggingFace Inference API with Groq provider for natural language generation
- **Source citations** with relevance scores shown for every answer
- **FastAPI backend** with `/query`, `/documents`, `/health`, `/rebuild-index` endpoints
- **Streamlit chat interface** with sample questions, chat history, and document retrieval slider
- **Fallback mode** — if LLM is unavailable, returns retrieved documents directly

## Knowledge Base Coverage

| Category | Documents |
|----------|-----------|
| NO.5 Seeds varieties | Hot Chilli, Mild Chilli, Hybrid Tomato, Cherry Tomato, Green Pepper, Long Brinjal |
| Bejo Seeds varieties | Golden Cabbage, White Cauliflower, Red Onion, Nantes Carrot, Giant Spinach, Hybrid Cucumber |
| Distribution guides | AP Seasonal Calendar, District-wise Preferences, Storage & Handling, Farmer FAQ |

## Sample Questions

- *"When should I plant cabbage in Andhra Pradesh?"*
- *"What is the price of Bejo Cauliflower seeds per kg packet?"*
- *"Which crops are best for Kharif season in Guntur?"*
- *"How much chilli seed do I need per acre?"*
- *"What are the storage guidelines for onion seeds?"*
- *"Which district has highest demand for tomato seeds?"*

## Quick Start

### Prerequisites
- Python 3.11
- HuggingFace account + API token (free at huggingface.co/settings/tokens)

### 1. Clone and setup
```bash
git clone https://github.com/bplpriya/seedsense.git
cd seedsense
pip install -r requirements.txt
```

### 2. Configure environment
Create a `.env` file in the root:
```
HUGGINGFACE_API_TOKEN=hf_your_token_here
```

### 3. Build FAISS index
```bash
python src/rag/pipeline.py
```

### 4. Start FastAPI backend
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Start Streamlit frontend
```bash
streamlit run frontend/app.py
```

### 6. Access
| Service | URL |
|---------|-----|
| Chat Interface | http://localhost:8501 |
| API Docs (Swagger) | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

## Tech Stack

- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Vector Store**: FAISS (IndexFlatIP with L2 normalization)
- **LLM: Llama-3.1-8B-Instruct via HuggingFace Inference API (Groq provider)
- **Framework**: LangChain, FastAPI, Streamlit
- **Language**: Python 3.11

## Project Structure

```
seedsense/
├── src/
│   ├── rag/
│   │   ├── knowledge_base.py    # 15 curated seed/crop documents
│   │   └── pipeline.py          # FAISS indexing + RAG query pipeline
│   └── api/
│       └── main.py              # FastAPI application
├── frontend/
│   └── app.py                   # Streamlit chat interface
├── faiss_index/                 # Generated vector index (auto-created)
├── .env                         # HuggingFace token (not committed)
├── requirements.txt
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | API health + RAG status |
| POST | `/query` | Ask a question, get answer + sources |
| GET | `/documents` | List all indexed documents |
| POST | `/rebuild-index` | Rebuild FAISS index from knowledge base |

## RAG Pipeline Details

1. **Ingestion**: 15 documents converted to text, embedded with all-MiniLM-L6-v2 (384-dim vectors)
2. **Indexing**: FAISS IndexFlatIP with L2 normalization for cosine similarity
3. **Retrieval**: Top-k documents retrieved for each query (k configurable, default 3)
4. **Generation**: Retrieved context + query sent to Llama-3.1-8B-Instruct via HuggingFace Groq provider
5. **Response**: Answer + source titles + relevance scores returned to user
