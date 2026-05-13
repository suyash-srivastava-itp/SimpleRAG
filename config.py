import os
from dotenv import load_dotenv

from llama_index.core import Settings
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.openai_like import OpenAILikeEmbedding


load_dotenv()

GITHUB_MODEL_API_KEY = os.getenv("GITHUB_TOKEN") or ""
GITHUB_MODEL_ENDPOINT = "https://models.inference.ai.azure.com"

my_llm = OpenAILike(
    model = "gpt-4o",
    api_base= GITHUB_MODEL_ENDPOINT,
    api_key= GITHUB_MODEL_API_KEY,
    is_chat_model=True
)

my_embeddings = OpenAILikeEmbedding(
    model_name = "text-embedding-3-small",
    api_base = GITHUB_MODEL_ENDPOINT,
    api_key = GITHUB_MODEL_API_KEY
)


Settings.embed_model = my_embeddings
Settings.llm = my_llm