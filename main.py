import sys
from dotenv import load_dotenv
from graph import run_research

# Ensure UTF-8 output encoding for Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def main():
    if len(sys.argv) < 2:
        print("Error: No research question provided.")
        print("Usage: python main.py \"<your research question>\"")
        sys.exit(1)
        
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        print("Error: Research query cannot be blank.")
        print("Usage: python main.py \"<your research question>\"")
        sys.exit(1)
        
    print("==========================================")
    print("Starting Autonomous Research Agent")
    print(f"Query: '{query}'")
    print("==========================================\n")
    
    try:
        final_state = run_research(query)
        
        sub_questions = final_state.get("sub_questions", [])
        report = final_state.get("report", "No report generated.")
        loop_count = final_state.get("loop_count", 0)
        verdict = final_state.get("critic_verdict", "N/A")
        
        print("\n--- Final Sub-Questions Explored ---")
        for i, sq in enumerate(sub_questions, 1):
            print(f" {i}. {sq}")
            
        print(f"\n--- Self-Correction Stats ---")
        print(f" Loop Count: {loop_count}")
        print(f" Critic Verdict: {verdict}")
        if final_state.get("critic_feedback"):
            print(f" Critic Feedback: {final_state.get('critic_feedback')}")
            
        print("\n==========================================")
        print("FINAL RESEARCH REPORT")
        print("==========================================\n")
        print(report)
        print("\n==========================================")
        
    except ValueError as ve:
        print(f"\nConfiguration Error: {ve}")
        sys.exit(1)
    except Exception as e:
        print(f"\nExecution Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
