# MSFoundryChunkingEmbedding

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Sentence-aware text chunking and embedding generation using **Microsoft Foundry** (Azure AI Foundry), via the standard OpenAI Python SDK pointed at the Azure OpenAI resource endpoint.

## What this does

1. **Chunking** — splits raw text into overlapping, sentence-aware chunks so semantic context isn't cut mid-sentence.
2. **Embedding** — sends each chunk to an Azure OpenAI / Foundry embedding deployment and returns the resulting vectors, ready to store in a vector index (e.g. Azure AI Search, FAISS, pgvector, etc.).

## Architecture notes

Microsoft Foundry currently exposes a few different endpoints depending on what you're doing:

| Need | Endpoint | Client |
|---|---|---|
| Agents, evaluations, project config | `https://<resource-name>.services.ai.azure.com/api/projects/<project-name>` | `azure-ai-projects` (`AIProjectClient`) |
| **Embeddings** | `https://<resource-name>.openai.azure.com/openai/v1/` | OpenAI Python SDK |
| Claude models in Foundry | `https://<resource-name>.services.ai.azure.com/anthropic` | `anthropic` SDK |

**Important:** embeddings are *not* served through the Foundry project endpoint — that endpoint only routes the Responses API. Calling embeddings against it returns a `404`. This repo talks directly to the Azure OpenAI resource-level `/openai/v1` endpoint instead, which is what Microsoft's docs specify for embeddings.

Authentication uses Microsoft Entra ID via `DefaultAzureCredential` (no API keys stored in code).

## Repository contents

```
.
├── foundry_chunk_embed.py   # chunking + embedding implementation
├── requirements.txt         # Python dependencies
├── .env                     # local environment config (not committed with real values)
└── README.md
```

## Requirements

- Python 3.9+
- An Azure subscription with a deployed Foundry / Azure OpenAI resource
- An embedding model deployed in that resource (e.g. `text-embedding-3-large`, `text-embedding-3-small`)
- Azure CLI logged in (`az login`) or another `DefaultAzureCredential`-compatible identity (managed identity, service principal, etc.)

## Setup

1. Clone the repo:

   ```bash
   git clone https://github.com/praveen11singh/MSFoundryChunkingEmbedding.git
   cd MSFoundryChunkingEmbedding
   ```

2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Authenticate with Azure:

   ```bash
   az login
   ```

4. Configure environment variables. Create a `.env` file (or export directly) with:

   ```env
   FOUNDRY_OPENAI_ENDPOINT=https://<your-resource-name>.openai.azure.com/openai/v1/
   FOUNDRY_EMBEDDING_DEPLOYMENT=text-embedding-3-large
   ```

   > `<your-resource-name>` is your Azure OpenAI / Foundry **resource** name (check the endpoint shown in the Azure portal for your resource — it may differ from your project name).

## Usage

Run the script directly to chunk and embed the built-in sample text:

```bash
python foundry_chunk_embed.py
```

Expected output looks like:

```
Created 2 chunks
  [0] (305 chars): Microsoft Foundry unifies models, agents, and tools behind a...
  [1] (256 chars): Each passage is then embedded into a vector so it can be...
Chunk 0: embedding dim = 3072
Chunk 1: embedding dim = 3072
```

### Using it in your own code

```python
from foundry_chunk_embed import chunk_text, embed_chunks

text = "Your long document text goes here..."

chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
embedded = embed_chunks(chunks)

for item in embedded:
    print(item["id"], len(item["embedding"]), item["text"][:60])
```

Each embedded item is a dict:

```python
{
    "id": 0,
    "text": "...",
    "embedding": [0.0123, -0.0456, ...],
    "start_char": 0,
    "end_char": 305,
}
```

## Configuration reference

| Variable | Description | Default |
|---|---|---|
| `FOUNDRY_OPENAI_ENDPOINT` | Azure OpenAI resource `/openai/v1/` endpoint | `https://<resource-name>.openai.azure.com/openai/v1/` |
| `FOUNDRY_EMBEDDING_DEPLOYMENT` | Name of your deployed embedding model | `text-embedding-3-large` |

Chunking parameters (`CHUNK_SIZE`, `CHUNK_OVERLAP`) are set as constants near the top of `foundry_chunk_embed.py` and can also be passed directly to `chunk_text()`.

## Notes & limitations

- Sentence splitting uses a lightweight regex (`re.split(r"(?<=[.!?])\s+", ...)`). For production use on messy or multilingual text, consider swapping in `nltk` or `spacy` for more robust sentence boundary detection.
- Chunk size/overlap are character-based, not token-based. If you need precise control relative to model token limits, consider adapting the chunker to use `tiktoken`.
- Embedding requests are batched (default batch size: 16) to reduce round trips — adjust `batch_size` in `embed_chunks()` for your throughput/rate-limit needs.

## Roadmap ideas

- [ ] Token-based chunking via `tiktoken`
- [ ] Direct write-through to Azure AI Search as a vector index
- [ ] CLI args for file input instead of hardcoded sample text
- [ ] Async batch embedding for large document sets

## License

N/A
