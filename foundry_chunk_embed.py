import os
import re
from dataclasses import dataclass
from typing import List

from openai import OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv

load_dotenv() 


# --------------------------------------------------------------------------
# 1. CONFIG
# --------------------------------------------------------------------------

AOAI_ENDPOINT = os.environ.get(
    "FOUNDRY_OPENAI_ENDPOINT",
    "https://<resource-name>.openai.azure.com/openai/v1/",
)
EMBEDDING_DEPLOYMENT = os.environ.get("FOUNDRY_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")

CHUNK_SIZE = 50       # target characters per chunk
CHUNK_OVERLAP = 5     # characters of overlap between consecutive chunks


# --------------------------------------------------------------------------
# 2. CHUNKING
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    id: int
    text: str
    start_char: int
    end_char: int


def split_into_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter (no extra deps). Swap in nltk/spacy for
    production-grade sentence boundary detection if needed."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sentences if s]


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Chunk]:
    """
    Sentence-aware chunking with character-based overlap.
    Groups sentences together until chunk_size is reached, then starts a new
    chunk that overlaps with the tail of the previous one (helps retrieval
    quality by preserving context across chunk boundaries).
    """
    sentences = split_into_sentences(text)
    chunks: List[Chunk] = []

    current_sentences: List[str] = []
    current_len = 0
    cursor = 0          # tracks position in original text
    chunk_id = 0

    def flush():
        nonlocal current_sentences, current_len, chunk_id
        if not current_sentences:
            return
        chunk_str = " ".join(current_sentences)
        start = cursor - len(chunk_str)
        chunks.append(Chunk(id=chunk_id, text=chunk_str, start_char=max(start, 0), end_char=cursor))
        chunk_id += 1

    for sentence in sentences:
        cursor += len(sentence) + 1  # +1 for the joining space
        current_sentences.append(sentence)
        current_len += len(sentence)

        if current_len >= chunk_size:
            flush()
            # build overlap: keep trailing sentences whose combined length <= chunk_overlap
            overlap_sentences = []
            overlap_len = 0
            for s in reversed(current_sentences):
                if overlap_len + len(s) > chunk_overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_len += len(s)
            current_sentences = overlap_sentences
            current_len = overlap_len

    flush()
    return chunks


# --------------------------------------------------------------------------
# 3. EMBEDDING (via Foundry project -> OpenAI-compatible client)
# --------------------------------------------------------------------------

def get_embeddings_client() -> OpenAI:
    """
    Direct OpenAI SDK client against the Azure OpenAI resource-level
    `/openai/v1` endpoint. This is the endpoint Microsoft's docs specify for
    embeddings (and for max OpenAI-API compatibility generally) -- the
    Foundry *project* endpoint does not route embedding calls.
    """
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://ai.azure.com/.default"
    )
    return OpenAI(base_url=AOAI_ENDPOINT, api_key=token_provider)


def embed_chunks(chunks: List[Chunk], deployment: str = EMBEDDING_DEPLOYMENT, batch_size: int = 16):
    """
    Embeds a list of Chunk objects. Batches requests to reduce round trips.
    Returns a list of dicts: {id, text, embedding, start_char, end_char}
    """
    results = []
    with get_embeddings_client() as client:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            response = client.embeddings.create(
                model=deployment,
                input=[c.text for c in batch],
            )
            for chunk, data in zip(batch, response.data):
                results.append(
                    {
                        "id": chunk.id,
                        "text": chunk.text,
                        "embedding": data.embedding,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                    }
                )
    return results


# --------------------------------------------------------------------------
# 4. EXAMPLE USAGE
# --------------------------------------------------------------------------

if __name__ == "__main__":
    sample_text = """
    Microsoft Foundry unifies models, agents, and tools behind a single
    project endpoint. Developers can access chat, embeddings, and agent
    capabilities without juggling multiple SDKs. Retrieval-augmented
    generation pipelines typically start by chunking source documents into
    smaller passages. Each passage is then embedded into a vector so it can
    be indexed and searched semantically. Good chunking preserves enough
    context per chunk while keeping chunks small enough for precise
    retrieval and to fit within embedding model token limits.
    """

    chunks = chunk_text(sample_text, chunk_size=200, chunk_overlap=40)
    print(f"Created {len(chunks)} chunks")
    for c in chunks:
        print(f"  [{c.id}] ({len(c.text)} chars): {c.text[:60]}...")

    embedded = embed_chunks(chunks)
    for e in embedded:
        print(f"Chunk {e['id']}: embedding dim = {len(e['embedding'])}")