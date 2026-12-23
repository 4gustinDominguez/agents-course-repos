import os
from pathlib import Path

from dotenv import load_dotenv
from smolagents import (
    CodeAgent,
    GradioUI,
    OpenAIServerModel,
    WikipediaSearchTool,
)

load_dotenv(Path(__file__).with_name(".env"))

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud")
OLLAMA_LOCAL_MODEL = os.getenv("OLLAMA_LOCAL_MODEL", "qwen2.5:7b")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")
OLLAMA_CLOUD_BASE_URL = os.getenv("OLLAMA_CLOUD_BASE_URL", "https://ollama.com/v1")
OLLAMA_LOCAL_BASE_URL = os.getenv("OLLAMA_LOCAL_BASE_URL", "http://localhost:11434/v1")


class OllamaFallbackModel:
    """Use a preferred Ollama model and switch to local Qwen if its request fails."""

    def __init__(self, primary: OpenAIServerModel, fallback: OpenAIServerModel):
        self.active_model = primary
        self.fallback_model = fallback

    def __getattr__(self, name):
        return getattr(self.active_model, name)

    def generate(self, *args, **kwargs):
        try:
            return self.active_model.generate(*args, **kwargs)
        except Exception as error:
            if self.active_model is self.fallback_model:
                raise
            print(
                f"Ollama model '{self.active_model.model_id}' failed "
                f"({error}). Falling back to '{self.fallback_model.model_id}'."
            )
            self.active_model = self.fallback_model
            return self.active_model.generate(*args, **kwargs)


def make_model():
    if OLLAMA_API_KEY:
        primary = OpenAIServerModel(
            model_id=OLLAMA_MODEL,
            api_base=OLLAMA_CLOUD_BASE_URL,
            api_key=OLLAMA_API_KEY,
            temperature=0.2,
        )
        print(
            f"Using Ollama Cloud model '{OLLAMA_MODEL}' when available; "
            f"local fallback is '{OLLAMA_LOCAL_MODEL}'."
        )
        fallback = OpenAIServerModel(
            model_id=OLLAMA_LOCAL_MODEL,
            api_base=OLLAMA_LOCAL_BASE_URL,
            api_key="ollama",
            temperature=0.2,
        )
        return OllamaFallbackModel(primary, fallback)

    print(f"OLLAMA_API_KEY is empty; using local Ollama model '{OLLAMA_LOCAL_MODEL}'.")
    return OpenAIServerModel(
        model_id=OLLAMA_LOCAL_MODEL,
        api_base=OLLAMA_LOCAL_BASE_URL,
        api_key="ollama",
        temperature=0.2,
    )


# Import our custom tools from their modules
from tools import HubStatsTool, RelevantDuckDuckGoSearchTool, WeatherInfoTool
from retriever import load_guest_dataset

model = make_model()

# Initialize the web search tool
search_tool = RelevantDuckDuckGoSearchTool()

# Wikipedia is a secondary source for stable biographical facts, not breaking news.
wikipedia_tool = WikipediaSearchTool(
    user_agent="AgenticRAGStudyExample/1.0 (Hugging Face Agents Course practice)",
    language="en",
    content_type="summary",
)
wikipedia_tool.description = (
    "Looks up a stable biographical summary on Wikipedia and returns its page URL. "
    "Use after guest_info_retriever returns NO_MATCH when asked for general background. "
    "Cite the returned Wikipedia URL and label the information as an external source; "
    "for recent developments use web_search instead."
)

# Initialize the weather tool
weather_info_tool = WeatherInfoTool()

# Initialize the Hub stats tool
hub_stats_tool = HubStatsTool()

# Load the guest dataset and initialize the guest info tool
guest_info_tool = load_guest_dataset()

def build_agent(model):
    return CodeAgent(
        tools=[
            guest_info_tool,
            wikipedia_tool,
            search_tool,
            weather_info_tool,
            hub_stats_tool,
        ],
        model=model,
        add_base_tools=False,
        planning_interval=3,
        max_steps=8,
    )


class AlfredUI(GradioUI):
    """Keep an independent agent and its memory in each Gradio session."""

    def interact_with_agent(self, prompt, messages, session_state):
        if "agent" not in session_state:
            session_state["agent"] = build_agent(make_model())
        # GradioUI calls run(reset=False), so subsequent turns reuse this memory.
        yield from super().interact_with_agent(prompt, messages, session_state)


alfred = build_agent(model)

if __name__ == "__main__":
    AlfredUI(alfred).launch(share=False)
