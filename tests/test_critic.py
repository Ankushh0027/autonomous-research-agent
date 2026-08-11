from unittest.mock import patch, MagicMock
from agents.critic import critic_node, route_after_critic

def test_critic_node_sufficient():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '{"verdict": "sufficient", "feedback": ""}'
    mock_llm.invoke.return_value = mock_response

    with patch("agents.critic.get_llm", return_value=mock_llm):
        state = {"query": "Q", "report": "R", "loop_count": 0}
        res = critic_node(state)
        assert res["critic_verdict"] == "sufficient"
        assert res["critic_feedback"] == ""
        assert res["loop_count"] == 1

def test_critic_node_insufficient():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '{"verdict": "insufficient", "feedback": "Needs more detail."}'
    mock_llm.invoke.return_value = mock_response

    with patch("agents.critic.get_llm", return_value=mock_llm):
        state = {"query": "Q", "report": "R", "loop_count": 0}
        res = critic_node(state)
        assert res["critic_verdict"] == "insufficient"
        assert res["critic_feedback"] == "Needs more detail."
        assert res["loop_count"] == 1

def test_critic_node_malformed_json_fallback():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Malformed text output"
    mock_llm.invoke.return_value = mock_response

    with patch("agents.critic.get_llm", return_value=mock_llm):
        state = {"query": "Q", "report": "R", "loop_count": 0}
        res = critic_node(state)
        assert res["critic_verdict"] == "sufficient"
        assert res["loop_count"] == 1

def test_route_after_critic_branches():
    # Branch 1: insufficient & loop_count 1 -> "planner"
    state_1 = {"critic_verdict": "insufficient", "loop_count": 1}
    assert route_after_critic(state_1) == "planner"

    # Branch 2: insufficient & loop_count 2 -> "end"
    state_2 = {"critic_verdict": "insufficient", "loop_count": 2}
    assert route_after_critic(state_2) == "end"

    # Branch 3: sufficient & loop_count 1 -> "end"
    state_3 = {"critic_verdict": "sufficient", "loop_count": 1}
    assert route_after_critic(state_3) == "end"
