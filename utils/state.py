import operator
from typing import TypedDict, List, Annotated

class ResearchState(TypedDict):
    """
    Shared state for the Autonomous Research Agent graph.
    Uses operator.add on list attributes to merge updates from nodes cleanly across loop passes.
    """
    query: str
    sub_questions: List[str]
    search_results: Annotated[List[dict], operator.add]
    report: str
    sources: Annotated[List[str], operator.add]
    critic_verdict: str  # "sufficient" | "insufficient"
    critic_feedback: str
    loop_count: int
