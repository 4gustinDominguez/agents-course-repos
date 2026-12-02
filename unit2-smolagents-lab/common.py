"""Shared model factory: smolagents on top of Ollama.

Configuration comes from environment variables (or a local .env file):

- OLLAMA_MODEL:   model tag, e.g. gemma4:31b-cloud (default: llama3.2)
- OLLAMA_API_KEY: if set, calls go to Ollama Cloud with this key.
                  If not set, calls go to the local Ollama server.

smolagents 1.26 builds its own InferenceClient with model and base_url together,
which huggingface_hub 2.x rejects. We build the client ourselves and pass it in.
"""

import os

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from smolagents import InferenceClientModel

load_dotenv()

# OLLAMA_BASE_URL = "http://localhost:11434/v1"  # local server only
# MODEL_ID = "llama3.2"                          # replaced by OLLAMA_MODEL below

OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
LOCAL_BASE_URL = "http://localhost:11434/v1"

OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "")
MODEL_ID = os.environ.get("OLLAMA_MODEL", "llama3.2")
BASE_URL = OLLAMA_CLOUD_BASE_URL if OLLAMA_API_KEY else LOCAL_BASE_URL


def make_model(model_id: str = MODEL_ID) -> InferenceClientModel:
    # client = InferenceClient(base_url=OLLAMA_BASE_URL, api_key="ollama", timeout=300)
    client = InferenceClient(base_url=BASE_URL, api_key=OLLAMA_API_KEY or "ollama", timeout=300)
    return InferenceClientModel(
        model_id=model_id,
        client=client,
        model=model_id,
        max_tokens=1200,
        temperature=0.2,
    )
