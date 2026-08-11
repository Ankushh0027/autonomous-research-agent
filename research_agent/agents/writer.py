from typing import Dict, Any, List, Tuple
from langchain_core.messages import SystemMessage, HumanMessage
from utils.state import ResearchState
from utils.llm import get_llm

WRITER_SYSTEM_PROMPT = """You are an expert research writer and analyst.
Your task is to synthesize collected web search findings into ONE comprehensive, structured research report.

CRITICAL INSTRUCTIONS:
1. Use markdown formatting with clear section headings.
2. Cite sources inline using bracketed numbers corresponding to the numbered Sources list provided (e.g., [1], [2]).
3. Explicitly flag any disagreements, conflicting facts, or discrepancies between sources.
4. STRICT NON-FABRICATION: Do NOT fabricate or hallucinate any facts, figures, or claims not supported by the provided research material.
5. End the report with a dedicated "## Sources" section listing every source index, title, and URL matching your inline citations.
"""

def _format_material(search_results: List[dict]) -> Tuple[str, List[dict]]:
    """
    Pure helper function to deduplicate search results by URL and format material text.
    Returns (formatted_material_string, ordered_unique_sources_list).
    """
    unique_sources = []
    url_to_index = {}
    
    for res in search_results:
        url = res.get("url", "")
        title = res.get("title", "Untitled Source")
        if url and url not in url_to_index:
            idx = len(unique_sources) + 1
            url_to_index[url] = idx
            unique_sources.append({"index": idx, "title": title, "url": url})

    research_material_blocks = []
    for res in search_results:
        sub_q = res.get("sub_question", "")
        title = res.get("title", "")
        url = res.get("url", "")
        content = res.get("content", "")
        source_idx = url_to_index.get(url, "N/A")
        
        block = f"Sub-question: {sub_q}\nSource [{source_idx}]: {title} ({url})\nContent: {content}\n"
        research_material_blocks.append(block)
        
    formatted_material = "\n---\n".join(research_material_blocks)
    return formatted_material, unique_sources

def writer_node(state: ResearchState) -> Dict[str, Any]:
    """
    Writer Node: Synthesizes search results into a single cited markdown report using _format_material.
    """
    query = state.get("query", "")
    search_results = state.get("search_results", [])
    
    formatted_material, unique_sources = _format_material(search_results)
    
    sources_list_str = "\n".join(
        [f"[{src['index']}] {src['title']} ({src['url']})" for src in unique_sources]
    )
    
    user_prompt = f"""Original Research Question: {query}

Numbered Reference Sources:
{sources_list_str if sources_list_str else 'No sources available.'}

Collected Research Material:
{formatted_material if formatted_material else 'No research material collected.'}

Synthesize a thorough, well-structured research report following all instructions.
"""

    llm = get_llm(temperature=0.2)
    messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt)
    ]
    
    response = llm.invoke(messages)
    report_text = response.content.strip()
    
    return {"report": report_text}
