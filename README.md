# LangChain learning playground

Hands-on examples for **LangChain** in Python: prompts, chat models, embeddings, chains, document loaders, text splitters, vector stores (Chroma), retrievers, runnables, and structured outputs.

## Prerequisites

- **Python 3.10+** (examples have been run with 3.10)
- API keys as needed (see [Environment variables](#environment-variables))

## Setup

### 1. Virtual environment (recommended)

```bash
cd langchain
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

If you use **uv**:

```bash
uv pip install -r requirements.txt
```

### 3. Environment variables

Create a `.env` file in the **repository root** (`langchain/.env`). It is gitignored—do not commit it.

```env
OPENAI_API_KEY=sk-...
```

Optional (depending on what you run):

```env
HF_TOKEN=hf_...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
```

Rules:

- Use the exact names LangChain expects (e.g. `OPENAI_API_KEY`, not `OpenAI_API_Key`).
- No spaces around `=` in `.env`.

Some notebooks load `.env` from both the current working directory and the parent folder so they still work when opened from a subfolder (for example `langchain-Retreivers/`).

## Repository layout

| Folder                        | Contents                                                                                                                 |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `langchain-Retreivers/`       | Jupyter notebook: Wikipedia retriever, vector-store retriever, FAISS, multi-query retriever, contextual compression, MMR |
| `langchain-chromadb/`         | Jupyter notebook + `chroma_demo.py`: Chroma + Hugging Face embeddings, persistence, similarity search                    |
| `langchain-document-loaders/` | Scripts: text, PDF, CSV, directory, web loaders                                                                          |
| `lanchain-text-splitters/`    | Scripts: length-based, semantic, code-aware splitting                                                                    |
| `ChatModels/`                 | OpenAI, Anthropic, Google Gemini, Hugging Face (API / local) chat examples                                               |
| `EmbeddingsModels/`           | OpenAI and Hugging Face embedding examples                                                                               |
| `LLM/`                        | Basic LLM demo                                                                                                           |
| `Prompts/`                    | Prompt templates, chat prompts, simple chatbot                                                                           |
| `Chains/`                     | Sequential, parallel, conditional chains                                                                                 |
| `Runnables/`                  | Runnable sequence, parallel, passthrough, lambda, branch                                                                 |
| `Output-Parsers/`             | String, JSON, Pydantic output parsers                                                                                    |
| `Structured-Outputs/`         | Structured output with JSON / Pydantic / TypedDict                                                                       |
| `requirements.txt`            | Pinned-style dependency list for pip                                                                                     |

## Running notebooks

1. Activate your venv and install Jupyter if needed: `pip install jupyter ipykernel`.
2. Register the kernel for your venv (optional):  
   `python -m ipykernel install --user --name=langchain --display-name="Python (langchain)"`
3. Open `langchain-retreivers.ipynb` or `chromadb.ipynb` and select the correct Python environment.

If you see `ModuleNotFoundError` for `langchain_chroma`, install into the **same** environment as the notebook kernel:

```bash
pip install langchain-chroma chromadb
```

Then restart the notebook kernel.

### Gotchas

- Do **not** name a file `chromadb.py` next to Chroma examples—it shadows the `chromadb` package. This repo uses `chroma_demo.py` instead.
- For OpenAI embeddings, ensure `OPENAI_API_KEY` is set; missing keys produce authentication errors from `langchain-openai`.

## Running scripts

From the repo root (or `cd` into the folder that contains the script):

```bash
python ChatModels/chatmodel_openai.py
python langchain-chromadb/chroma_demo.py
```

Adjust paths if your shell’s current directory differs.

## License

This project is licensed under the **MIT License**. The full text is included below and duplicated in [`LICENSE`](LICENSE) at the repository root.

Permission is granted to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the materials in this repository, subject to the conditions stated in the license. The software is provided **as is**, without warranty of any kind.


