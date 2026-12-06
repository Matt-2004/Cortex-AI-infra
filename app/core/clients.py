"""
clients.py: the model clients, created once and shared. (Postgres lives in repositories/.)

RETURNS
  groq_client    groq.AsyncGroq         chat model (GROQ_LLM_MODEL) for answers;
                                        async, so `await ...create()` / `async for chunk in stream` work
  GROQ_EXTRA     dict                   extra create() arguments for the model in use
  embed_model    VoyageEmbedding        Voyage AI voyage-4, EMBED_DIM-dim vectors
                                        (the local Ollama model is commented out at the bottom)
"""

from groq import AsyncGroq
# from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.embeddings.voyageai import VoyageEmbedding

from app.core import config

groq_client = AsyncGroq(api_key=config.GROQ_LLM_MODEL_API_KEY)

# gpt-oss models think before answering, and the thinking counts against max_completion_tokens;
# "low" keeps it short so the answer isn't cut off. Other models don't accept this argument.
GROQ_EXTRA = {"reasoning_effort": "low"} if "gpt-oss" in config.GROQ_LLM_MODEL else {}

# marks questions as input_type="query" and chunks as "document" by itself
embed_model = VoyageEmbedding(
    model_name=config.VOYAGE_MODEL,
    voyage_api_key=config.VOYAGE_API_KEY,
    output_dimension=config.EMBED_DIM,
)

# Local Ollama
# embed_model = OllamaEmbedding(
#     model_name=config.EMBED_MODEL,
#     base_url=config.OLLAMA_URL,
#     query_instruction="search_query:",
#     text_instruction="search_document:",
# )
