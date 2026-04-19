# GenAI Design Pattern Practice

A hands-on collection of Python scripts exploring Generative AI design patterns using Anthropic Claude, LlamaIndex, LangChain, and related frameworks. All examples use a financial policy document (`financial_text_example.txt`) as the primary data source.

---

## Tech Stack

| Tool | Version | Role |
|------|---------|------|
| `anthropic` | 0.93.0 | Direct Claude API client |
| `pydantic-ai` | 1.75.0 | Agent framework (not in requirements.txt) |
| `llama-index-core` | 0.14.20 | RAG pipeline & indexing |
| `llama-index-llms-anthropic` | 0.11.2 | Claude integration for LlamaIndex |
| `openai` | 2.31.0 | OpenAI GPT client |
| `chromadb` | 1.5.7 | Vector store |
| `sentence-transformers` | 5.4.0 | Embeddings |
| `torch` | 2.10.0 | PyTorch backend |

---

## Scripts

### Foundations
| File | Description |
|------|-------------|
| `p0_pyPracr.py` | Python fundamentals practice |
| `p1.py` | PydanticAI agent with `claude-sonnet-4-6` via `AnthropicProvider` |
| `p1_prac2.py` / `p1_prac3.py` / `p1_prac4.py` | PydanticAI agent practice variants |
| `p2_raw_anthropic.py` | Raw Anthropic SDK usage — direct `client.messages.create()` call |
| `p3_inverntory.py` | Inventory management example with Claude |
| `p4_Llama_basic.py` / `p4_practic.py` | Basic LlamaIndex document indexing |

### RAG (Retrieval-Augmented Generation)
| File | Description |
|------|-------------|
| `p6_basic_rag.py` | Core RAG pipeline: document → nodes → BM25 retriever → query engine |
| `p6_basic_rag_prac01.py` | RAG practice: chunking with `SentenceSplitter`, custom node IDs, node inspection |
| `p6_basic_rag_prac02.py` | RAG practice variant |
| `p6_basic_rag_prac03.py` | RAG practice variant |

### Semantic Processing
| File | Description |
|------|-------------|
| `p7_semantic_vectorizer.py` | Semantic vectorisation of document chunks |
| `p7_semantic_chunking.py` | Semantic chunking with `SummaryIndex` and query engine |
| `p7_semantic_tables.py` | Semantic processing of tabular data |

### Reasoning Patterns
| File | Description |
|------|-------------|
| `p8_CoT.py` | Chain-of-Thought (CoT) prompting with LlamaIndex RAG |
| `p8_ToT.py` | Tree-of-Thoughts (ToT) — generates strategies, scores them with Claude, visualises with `treelib` |

### Other
| File | Description |
|------|-------------|
| `p9_opne_ai.py` | OpenAI GPT-4o client — `ask_gpt()` helper with error handling |
| `ft_frontier_model.py` | Fine-tuning / frontier model exploration |
| `schema.py` | Shared Pydantic schemas |
| `chapter_1.py` | Chapter 1 exercises |

---

## Data

| File | Description |
|------|-------------|
| `financial_text_example.txt` | Nonprofit financial policy document (Family Advocacy Network) — used as the RAG corpus across all examples |

---

## Setup

1. Create a `keys.env` file in the parent directory with:
   ```
   ANTHROPIC_API_KEY=sk-...
   OPENAI_API_KEY=sk-...
   ```
2. Install dependencies:
   ```bash
   pip install -r requirments.txt
   pip install pydantic-ai
   ```
3. Run any script directly:
   ```bash
   python p6_basic_rag_prac01.py
   ```
