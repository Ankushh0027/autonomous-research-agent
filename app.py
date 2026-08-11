import streamlit as st
from dotenv import load_dotenv
from graph import run_research

load_dotenv()

st.set_page_config(
    page_title="Autonomous Research Agent",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Autonomous Research Agent")
st.markdown(
    "An agentic AI research assistant with **self-correction**, powered by **LangGraph**, "
    "**Groq (`llama-3.3-70b-versatile`)**, and **Tavily Web Search**."
)

query = st.text_input(
    "Enter your research query:",
    placeholder="e.g. What are the key technical breakthroughs in solid-state batteries in 2026?",
    key="research_query"
)

run_button = st.button("🚀 Run Research", type="primary")

if run_button:
    if not query.strip():
        st.warning("Please enter a valid research query.")
    else:
        with st.spinner("Autonomous Agent at work... Planning, searching, writing, and self-critiquing..."):
            try:
                final_state = run_research(query)
                
                sub_questions = final_state.get("sub_questions", [])
                report = final_state.get("report", "")
                loop_count = final_state.get("loop_count", 0)
                verdict = final_state.get("critic_verdict", "N/A")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(label="Total Loop Passes", value=loop_count)
                with col2:
                    st.metric(label="Critic Verdict", value=verdict.capitalize())
                
                if sub_questions:
                    with st.expander("📌 Sub-Questions Explored by Agent", expanded=True):
                        for i, sq in enumerate(sub_questions, 1):
                            st.write(f"**{i}.** {sq}")
                
                st.markdown("---")
                st.subheader("📑 Final Research Report")
                st.markdown(report)
                
            except ValueError as ve:
                st.error(f"Configuration Error: {str(ve)}")
            except Exception as e:
                st.error(f"Execution Error: {str(e)}")
