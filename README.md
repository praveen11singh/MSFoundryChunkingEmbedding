# Foundry Chunking Embedding

A small Python repository for sentence-aware text chunking and Azure OpenAI/Foundry-compatible embeddings.

## Overview

This project:
- Splits text into sentence-aware chunks
- Preserves overlap between chunks for better retrieval quality
- Embeds chunks using Azure OpenAI / Foundry via the OpenAI Python SDK

## Requirements

Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file with your Azure Foundry/OpenAI endpoint and optional deployment name:

```env
FOUNDRY_OPENAI_ENDPOINT=https://<resource-name>.openai.azure.com/openai/v1/
FOUNDRY_EMBEDDING_DEPLOYMENT=text-embedding-3-large
```

The script uses Azure authentication through `DefaultAzureCredential`.

## Usage

Run the script directly:

```bash
python foundry_chunk_embed.py
```

The example in `foundry_chunk_embed.py` creates chunks for sample text and embeds them.

## File

- `foundry_chunk_embed.py` - chunking and embedding implementation
- `requirements.txt` - package dependencies

## Notes

- The chunking logic is lightweight and uses a regex sentence splitter.
- For production, consider using a more robust sentence tokenizer such as `nltk` or `spacy`.
