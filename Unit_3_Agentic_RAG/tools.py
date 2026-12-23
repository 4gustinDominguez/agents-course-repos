import re
from smolagents import DuckDuckGoSearchTool
from smolagents import Tool
import random
from huggingface_hub import list_models


SEARCH_INTENT_WORDS = {
    "about", "current", "fact", "facts", "find", "for", "from", "information",
    "latest", "news", "official", "recent", "search", "source", "sources",
    "the", "today", "web",
}
RESULT_LINK_PATTERN = re.compile(r"^\[([^\]]+)\]\((https?://[^)]+)\)", re.MULTILINE)


class RelevantDuckDuckGoSearchTool(Tool):
    name = "web_search"
    description = (
        "Searches the public web for current information and returns only results "
        "whose title or URL matches the subject in the query. If it returns "
        "NO_RELEVANT_RESULTS, do not state current facts from that search."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "Include the guest/person's name and the specific current fact to find.",
        }
    }
    output_type = "string"

    def __init__(self):
        self.is_initialized = False
        self.search = DuckDuckGoSearchTool()

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {
            token.lower()
            for token in re.findall(r"[^\W_]+", text, re.UNICODE)
            if len(token) > 2 and token.lower() not in SEARCH_INTENT_WORDS
        }

    def forward(self, query: str):
        try:
            raw_results = self.search.forward(query)
        except Exception as error:
            return (
                "NO_RELEVANT_RESULTS: DuckDuckGo search failed and returned no "
                f"usable results ({type(error).__name__}). Do not invent current facts."
            )
        matches = list(RESULT_LINK_PATTERN.finditer(raw_results))
        query_terms = self._terms(query)
        relevant_results = []
        minimum_overlap = min(2, len(query_terms))

        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(raw_results)
            result_block = raw_results[match.start():end].strip()
            title, url = match.groups()
            overlap = query_terms.intersection(
                self._terms(f"{title} {url} {result_block}")
            )
            if len(overlap) >= minimum_overlap > 0:
                relevant_results.append(result_block)

        if not relevant_results:
            return (
                "NO_RELEVANT_RESULTS: DuckDuckGo returned no result matching the "
                "subject in the query. Do not infer or invent a current fact from "
                "these results. Try a different query or say the information could "
                "not be verified."
            )
        return "## Relevant Search Results\n\n" + "\n\n".join(relevant_results)


class WeatherInfoTool(Tool):
    name = "weather_info"
    description = "Fetches dummy weather information for a given location."
    inputs = {
        "location": {
            "type": "string",
            "description": "The location to get weather information for."
        }
    }
    output_type = "string"

    def forward(self, location: str):
        # Dummy weather data
        weather_conditions = [
            {"condition": "Rainy", "temp_c": 15},
            {"condition": "Clear", "temp_c": 25},
            {"condition": "Windy", "temp_c": 20}
        ]
        # Randomly select a weather condition
        data = random.choice(weather_conditions)
        return f"Weather in {location}: {data['condition']}, {data['temp_c']}°C"

class HubStatsTool(Tool):
    name = "hub_stats"
    description = "Fetches the most downloaded model from a specific author on the Hugging Face Hub."
    inputs = {
        "author": {
            "type": "string",
            "description": "The username of the model author/organization to find models from."
        }
    }
    output_type = "string"

    def forward(self, author: str):
        try:
            # List models from the specified author, sorted by downloads
            models = list(list_models(author=author, sort="downloads", limit=1))

            if models:
                model = models[0]
                return f"The most downloaded model by {author} is {model.id} with {model.downloads:,} downloads."
            else:
                return f"No models found for author {author}."
        except Exception as e:
            return f"Error fetching models for {author}: {str(e)}"
