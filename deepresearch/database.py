import os
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from .model_providers import embedding_model_route

DATA_DIR = "./research_papers"

for directory in (DATA_DIR,):
    if not os.path.exists(directory):
        os.makedirs(directory)


@lru_cache(maxsize=1)
def get_embedding_provider() -> OpenAIEmbeddings:
    """Return the configured embedding client without starting a network-facing vector service.

    Chunk vectors are persisted alongside their structured records.  Keeping the
    provider and storage contracts separate avoids coupling retrieval to a
    vulnerable or deployment-specific vector database implementation.
    """

    route = embedding_model_route()
    return OpenAIEmbeddings(
        model=route.model,
        openai_api_key=route.api_key,
        openai_api_base=route.base_url,
        check_embedding_ctx_length=False,
        max_retries=0,
        timeout=route.timeout_seconds,
    )
