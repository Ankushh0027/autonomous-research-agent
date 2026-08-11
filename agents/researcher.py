import os
from typing import Optional, Dict, Any
from tavily import TavilyClient
from utils.state import ResearchState

_tavily_client: Optional[TavilyClient] = None

def get_tavily_client() -> TavilyClient:
    """
    Lazily instantiates and returns the singleton TavilyClient instance.
    Raises ValueError with a signup link if TAVILY_API_KEY is missing.
    """
    global _tavily_client
    if _tavily_client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError(
                "TAVILY_API_KEY is missing from environment variables. "
                "Please sign up for a free API key at https://tavily.com and set it in your .env file."
            )
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client

def researcher_node(state: ResearchState) -> Dict[str, Any]:
    """
    Researcher Node: Calls Tavily search for each sub-question,
    collects title/url/content for every result, and updates search_results and sources lists.
    """
    sub_questions = state.get("sub_questions", [])
    if not sub_questions and state.get("query"):
        sub_questions = [state.get("query")]

    client = get_tavily_client()
    search_results = []
    sources = []

    for sub_q in sub_questions:
        try:
            response = client.search(
                query=sub_q,
                search_depth="basic",
                max_results=3
            )
            results = response.get("results", [])
            for res in results:
                title = res.get("title", "No Title")
                url = res.get("url", "")
                content = res.get("content", "")
                
                search_results.append({
                    "sub_question": sub_q,
                    "title": title,
                    "url": url,
                    "content": content
                })
                if url:
                    sources.append(f"{title} ({url})")
        except Exception as e:
            search_results.append({
                "sub_question": sub_q,
                "title": "Search Failed",
                "url": "",
                "content": f"Failed to retrieve search results for query '{sub_q}': {str(e)}"
            })

    return {
        "search_results": search_results,
        "sources": sources
    }
