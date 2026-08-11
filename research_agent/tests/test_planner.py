from unittest.mock import patch, MagicMock
from agents.planner import planner_node

def test_planner_clean_json():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '["What is A?", "What is B?"]'
    mock_llm.invoke.return_value = mock_response

    with patch("agents.planner.get_llm", return_value=mock_llm):
        state = {"query": "Test Query"}
        res = planner_node(state)
        assert res["sub_questions"] == ["What is A?", "What is B?"]

def test_planner_fenced_json():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '```json\n["What is A?", "What is B?"]\n```'
    mock_llm.invoke.return_value = mock_response

    with patch("agents.planner.get_llm", return_value=mock_llm):
        state = {"query": "Test Query"}
        res = planner_node(state)
        assert res["sub_questions"] == ["What is A?", "What is B?"]

def test_planner_malformed_json_fallback():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Invalid non-json output"
    mock_llm.invoke.return_value = mock_response

    with patch("agents.planner.get_llm", return_value=mock_llm):
        state = {"query": "Fallback Query"}
        res = planner_node(state)
        assert res["sub_questions"] == ["Fallback Query"]

def test_planner_critic_feedback_propagation():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '["Gap Question 1?"]'
    mock_llm.invoke.return_value = mock_response

    with patch("agents.planner.get_llm", return_value=mock_llm):
        state = {"query": "Main Query", "critic_feedback": "Missing section on safety."}
        res = planner_node(state)
        assert res["sub_questions"] == ["Gap Question 1?"]
        
        # Verify critic_feedback was injected into human message
        invoked_messages = mock_llm.invoke.call_args[0][0]
        human_content = invoked_messages[1].content
        assert "Missing section on safety." in human_content
