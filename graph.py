from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from utils.state import ResearchState
from agents.planner import planner_node
from agents.researcher import researcher_node
from agents.writer import writer_node
from agents.critic import critic_node, route_after_critic

def build_graph():
    """
    Constructs and compiles the self-correcting LangGraph state graph.
    Nodes: planner -> researcher -> writer -> critic
    Conditional edge from critic: route_after_critic -> "planner" | END
    """
    builder = StateGraph(ResearchState)
    
    # Add nodes
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("writer", writer_node)
    builder.add_node("critic", critic_node)
    
    # Set entry point
    builder.set_entry_point("planner")
    
    # Add linear edges
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "writer")
    builder.add_edge("writer", "critic")
    
    # Add conditional edge from critic
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "planner": "planner",
            "end": END
        }
    )
    
    return builder.compile()

def run_research(query: str) -> dict:
    """
    Main entrypoint function to execute the research agent pipeline.
    Initializes state (including loop_count: 0) and returns final state.
    """
    load_dotenv()
    graph = build_graph()
    
    initial_state: ResearchState = {
        "query": query,
        "sub_questions": [],
        "search_results": [],
        "report": "",
        "sources": [],
        "critic_verdict": "",
        "critic_feedback": "",
        "loop_count": 0
    }
    
    final_state = graph.invoke(initial_state)
    return final_state
