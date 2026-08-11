import json
import re
from typing import Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from utils.state import ResearchState
from utils.llm import get_llm

CRITIC_SYSTEM_PROMPT = """You are a critical research editor.
Your job is to evaluate a draft research report against the user's original research question.

EVALUATION CRITERIA:
- Are there missing important angles, perspective gaps, or unaddressed sub-topics?
- Are claims vague, unsupported, or incomplete?

CRITICAL FORMATTING INSTRUCTIONS:
- You MUST return ONLY a JSON object with two keys: "verdict" and "feedback".
- "verdict" MUST be either "sufficient" or "insufficient".
- "feedback" MUST be a brief string explaining what is missing (or empty string if sufficient).
- Do NOT wrap the JSON in markdown code fences (e.g., do NOT use ```json or ```).
- Do NOT include any preamble or extra text.

EXAMPLE OUTPUT:
{"verdict": "insufficient", "feedback": "The report lacks technical details on solid-electrolyte interphase stability."}
"""

def critic_node(state: ResearchState) -> Dict[str, Any]:
    """
    Critic Node: Evaluates report completeness against original query.
    Increments loop_count by 1.
    Falls back to verdict="sufficient" on JSON parse errors.
    """
    query = state.get("query", "")
    report = state.get("report", "")
    loop_count = state.get("loop_count", 0) + 1
    
    llm = get_llm(temperature=0.0)
    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=f"Original Query: {query}\n\nDraft Report:\n{report}")
    ]
    
    verdict = "sufficient"
    feedback = ""
    
    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Defensively strip markdown code fences
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        content = content.strip()
        
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            raw_verdict = str(parsed.get("verdict", "")).strip().lower()
            if raw_verdict in ["sufficient", "insufficient"]:
                verdict = raw_verdict
            feedback = str(parsed.get("feedback", "")).strip()
    except Exception:
        # Fallback to "sufficient" on parsing failure to avoid blocking the pipeline
        verdict = "sufficient"
        feedback = ""

    return {
        "critic_verdict": verdict,
        "critic_feedback": feedback,
        "loop_count": loop_count
    }

def route_after_critic(state: ResearchState) -> str:
    """
    Pure router function determining graph navigation after Critic evaluation.
    Returns "planner" if verdict is "insufficient" AND loop_count < 2.
    Otherwise returns "end".
    """
    verdict = state.get("critic_verdict", "sufficient")
    loop_count = state.get("loop_count", 0)
    
    if verdict == "insufficient" and loop_count < 2:
        return "planner"
    return "end"
