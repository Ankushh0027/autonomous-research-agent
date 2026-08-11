# 🔍 Autonomous Research Agent

[![CI Status](https://github.com/your-username/research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/research-agent/actions)
[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![LLM](https://img.shields.io/badge/LLM-Groq%20Llama--3.3--70b-purple.svg)](https://console.groq.com/)
[![Web Search](https://img.shields.io/badge/Search-Tavily%20API-green.svg)](https://tavily.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An agentic, self-correcting AI system that takes a complex research question, autonomously decomposes it into targeted sub-questions, searches the live web, synthesizes a fully cited markdown report, **critiques its own draft for gaps**, and loops back to refine missing angles — all with zero human intervention after the initial prompt.

---

## 🌟 Key Features

- **🤖 Multi-Node Agent State Machine**: Built on **LangGraph** using explicit state graphs, nodes, and conditional edge routing.
- **🔄 Autonomous Self-Correction Loop**: Closed-loop Critic node evaluates reports for factual gaps or missing sub-topics and feeds targeted critique back to the Planner.
- **⚡ Free-Tier Supercharged Stack**: Powered by Groq's ultra-fast `llama-3.3-70b-versatile` LLM and Tavily's AI Web Search API.
- **🛡️ Deterministic Loop Safeguards**: Loop cap strictly bounded at max 2 passes with defensive JSON parsing fallbacks to prevent infinite recursion.
- **📑 Deduplicated Inline Citations**: Automatic source deduplication indexing inline `[1]`, `[2]` citations with a matching Sources section.
- **🧪 100% Mocked Pytest Suite**: Full test coverage with zero API key dependencies running in under 1 second.
- **🚀 Dual Interface**: Includes both an interactive **Streamlit Web UI** (with live metric badges) and a headless **CLI**.
- **⚙️ Production-Ready CI**: Automated GitHub Actions workflow testing every push and pull request.

---

## 📐 Architecture & Control Flow

```
                              ┌────────────────────────────────────────┐
                              │               User Query               │
                              └───────────────────┬────────────────────┘
                                                  │
                                                  ▼
                                         ┌─────────────────┐
                                         │  Planner Node   │ ◄───────────────────────────┐
                                         └────────┬────────┘                             │
                                                  │                                      │
                                                  ▼                                      │
                                         ┌─────────────────┐                             │
                                         │ Researcher Node │                             │ Loop back with
                                         └────────┬────────┘                             │ Critic Feedback
                                                  │                                      │ (If verdict == "insufficient"
                                                  ▼                                      │  AND loop_count < 2)
                                         ┌─────────────────┐                             │
                                         │   Writer Node   │                             │
                                         └────────┬────────┘                             │
                                                  │                                      │
                                                  ▼                                      │
                                         ┌─────────────────┐                             │
                                         │   Critic Node   ├─────────────────────────────┘
                                         └────────┬────────┘
                                                  │
                                                  │ (If verdict == "sufficient"
                                                  │  OR loop_count >= 2)
                                                  ▼
                                       ┌─────────────────────┐
                                       │ Final Cited Report  │
                                       └─────────────────────┘
```

### Node Responsibilities

| Node | Function | Responsibility |
| :--- | :--- | :--- |
| **Planner** | `planner_node` | Decomposes the research prompt into 2–4 web-searchable sub-questions. If critic feedback is present from a previous pass, injects it into the prompt to generate sub-questions targeting missing research gaps. |
| **Researcher** | `researcher_node` | Executes basic-depth live web searches via Tavily API for each sub-question and accumulates structured search items (`title`, `url`, `content`). |
| **Writer** | `writer_node` | Formats accumulated research using `_format_material` to deduplicate URLs and index sources `[1]`, `[2]`, synthesizing a structured markdown report with inline citations. |
| **Critic** | `critic_node` | Evaluates report completeness against original query. Increments `loop_count` and outputs `{"verdict": "sufficient"|"insufficient", "feedback": "..."}`. |
| **Router** | `route_after_critic` | Pure conditional routing function determining whether to loop back to `planner` or exit to `END`. |

---

## 🛠️ Tech Stack & Requirements

| Component | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **LLM Engine** | Groq API (`llama-3.3-70b-versatile`) | `langchain-groq` | Reasoning, planning, writing, and self-critique |
| **Web Search** | Tavily API | `tavily-python` | High-quality live web search retrieval |
| **Orchestration** | LangGraph | `langgraph` | Explicit state graph management & conditional looping |
| **Web Framework** | Streamlit | `streamlit` | Interactive web dashboard with real-time stats |
| **Testing** | pytest | `pytest` | Mocked unit test suite |
| **CI/CD** | GitHub Actions | `actions/checkout@v4` | Automated testing pipeline |
| **Environment** | python-dotenv | `python-dotenv` | Secret environment variable management |

---

## 📁 Repository Structure

```
.
├── agents/
│   ├── __init__.py
│   ├── planner.py       # Decomposes query into sub-questions (handles feedback loop)
│   ├── researcher.py    # Tavily client lazy singleton & search collector
│   ├── writer.py        # Report generator & pure _format_material deduplicator
│   └── critic.py        # Evaluates report completeness & pure conditional router
├── utils/
│   ├── __init__.py
│   ├── llm.py           # ChatGroq factory with explicit API key error handling
│   └── state.py         # ResearchState TypedDict definition with operator.add reducers
├── tests/
│   ├── __init__.py
│   ├── test_planner.py  # Mocked LLM tests for Planner & feedback propagation
│   ├── test_critic.py   # Mocked LLM tests for Critic & route_after_critic branches
│   └── test_writer.py   # Unit tests for _format_material & Writer node
├── .github/
│   └── workflows/
│       └── ci.yml      # Continuous integration workflow for GitHub Actions
├── graph.py              # LangGraph compilation & workflow runner
├── main.py               # Command Line Interface (CLI) entry point
├── app.py                # Streamlit Web UI application
├── requirements.txt      # Python dependencies
├── pytest.ini            # Pytest execution configuration
├── .env.example           # API key template file
├── .gitignore            # Git exclusion rules for secrets & cache
└── README.md             # Production documentation
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.11+ installed.
- Free API keys from:
  - [Groq Console](https://console.groq.com/keys)
  - [Tavily AI Search](https://tavily.com/)

### 2. Installation
Clone the repository and install dependencies:

```bash
# Clone repository
git clone https://github.com/your-username/research-agent.git
cd research-agent

# Create and activate virtual environment
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. Environment Setup
Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
TAVILY_API_KEY=tvly-your_tavily_api_key_here
```

---

## 💻 Usage

### Command Line Interface (CLI)
Run a research query directly from your terminal:

```bash
python main.py "What are the latest breakthroughs in solid-state batteries in 2026?"
```

**Sample Output:**
```
==========================================
Starting Autonomous Research Agent
Query: 'What are the latest breakthroughs in solid-state batteries in 2026?'
==========================================

--- Final Sub-Questions Explored ---
 1. What are the current advancements in solid-state battery technology?
 2. What companies are leading solid-state battery commercialization in 2026?
 3. What are the main benefits and challenges of solid-state vs liquid batteries?

--- Self-Correction Stats ---
 Loop Count: 1
 Critic Verdict: Sufficient

==========================================
FINAL RESEARCH REPORT
==========================================
...
```

### Streamlit Web Dashboard
Launch the interactive web UI:

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` to use the search bar, view real-time loop metrics, and explore the generated markdown report.

---

## 🧪 Testing & Quality Assurance

The project includes a 100% mocked unit test suite using `pytest`. All LLM and Tavily API calls are intercepted using `unittest.mock.patch`, meaning tests run in **under 1 second with zero API key dependencies or costs**.

Run tests locally:

```bash
# Using virtual environment python
.\.venv\Scripts\python -m pytest -v

# Or after activating venv:
pytest -v
```

**Test Coverage Summary:**
- **`test_planner.py`**: Clean JSON parsing, markdown-fenced JSON stripping, malformed JSON fallback to `[query]`, and critic feedback prompt injection.
- **`test_critic.py`**: Verdict parsing ("sufficient"/"insufficient"), malformed fallback handling, and all 3 conditional routing branches in `route_after_critic`.
- **`test_writer.py`**: Pure unit tests for `_format_material` URL deduplication + mocked `writer_node` execution.

---

## ☁️ Deployment

### Streamlit Community Cloud (Free)
1. Push your repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and select your repository.
3. In **Advanced Settings** -> **Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   TAVILY_API_KEY = "tvly-..."
   ```
4. Click **Deploy**.

### Hugging Face Spaces (Free)
1. Create a new Space on Hugging Face using the **Streamlit** SDK.
2. Push your project repository to the HF Space remote.
3. Add `GROQ_API_KEY` and `TAVILY_API_KEY` under **Space Settings -> Repository Secrets**.

---

## 🛣️ Roadmap & Future Extensions

- [ ] **Parallelized Tavily Search**: Execute search calls concurrently across sub-questions using LangGraph parallel node execution.
- [ ] **Session Checkpointing & Memory**: Integrate LangGraph `MemorySaver` to persist multi-session user research threads.
- [ ] **Local RAG Fallback**: Allow switching web search with local vector databases (ChromaDB / FAISS) for private document analysis.
- [ ] **Domain Authority Scoring**: Add a source filtering node to rank search results by domain reputation before writing.

---

## 📄 Resume / Portfolio Highlights

> *"Architected and deployed an autonomous, self-correcting research agent using LangGraph, Groq (Llama-3.3-70b), and Tavily API that decomposes complex queries, executes web search retrieval, and evaluates draft quality in a closed critique loop."*

> *"Engineered zero-cost CI testing with 100% mocked Pytest suites and GitHub Actions, ensuring deterministic loop boundaries and robust error recovery across LLM JSON parsing failures."*

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
