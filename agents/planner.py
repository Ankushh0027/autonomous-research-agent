import json
import re
from typing import Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from utils.state import ResearchState
from utils.llm import get_llm

PLANNER_SYSTEM_PROMPT = """You are a research planning assistant.
Your task is to take a research query and break it down into 2 to 4 specific, web-searchable sub-questions.

CRITICAL FORMATTING INSTRUCTIONS:
- Return ONLY a JSON array of strings containing the sub-questions. Example: ["Sub question 1?", "Sub question 2?"]
- Do NOT wrap the JSON in markdown code fences (e.g., do NOT use ```json or ```).
- Do NOT include any intro, explanation, or commentary.
"""

def planner_node(state: ResearchState) -> Dict[str, Any]:
    """
    Planner Node: Decomposes the user query into 2-4 web-searchable sub-questions.
    If state contains critic_feedback from a prior pass, injects it into the prompt.
    Falls back to [query] on JSON parsing failure.
    """
    query = state.get("query", "")
    critic_feedback = state.get("critic_feedback", "").strip()
    llm = get_llm(temperature=0.2)
    
    user_content = f"Research Query: {query}"
    if critic_feedback:
        user_content += f"\n\nCritic Feedback from Previous Pass:\nThe previous draft report had gaps: {critic_feedback}\nGenerate sub-questions specifically targeting and filling these missing gaps."
    
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=user_content)
    ]
    
    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Defensively strip accidental markdown fences if present
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        content = content.strip()
        
        parsed = json.loads(content)
        if isinstance(parsed, list) and len(parsed) > 0:
            sub_questions = [str(q).strip() for q in parsed if str(q).strip()]
        else:
            sub_questions = [query]
    except Exception:
        # Fallback gracefully to original query if parsing fails or LLM gives invalid JSON
        sub_questions = [query]

    return {"sub_questions": sub_questions}
