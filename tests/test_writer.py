from unittest.mock import patch, MagicMock
from agents.writer import _format_material, writer_node

def test_format_material_deduplication():
    search_results = [
        {"sub_question": "SQ1", "title": "Title A", "url": "https://a.com", "content": "Content A1"},
        {"sub_question": "SQ2", "title": "Title A Duplicate", "url": "https://a.com", "content": "Content A2"},
        {"sub_question": "SQ2", "title": "Title B", "url": "https://b.com", "content": "Content B"},
    ]
    formatted, unique_sources = _format_material(search_results)
    
    assert len(unique_sources) == 2
    assert unique_sources[0] == {"index": 1, "title": "Title A", "url": "https://a.com"}
    assert unique_sources[1] == {"index": 2, "title": "Title B", "url": "https://b.com"}
    assert "Source [1]: Title A" in formatted
    assert "Source [1]: Title A Duplicate" in formatted
    assert "Source [2]: Title B" in formatted

def test_writer_node_mocked():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Generated Report Text [1]"
    mock_llm.invoke.return_value = mock_response

    with patch("agents.writer.get_llm", return_value=mock_llm):
        state = {
            "query": "Test Q",
            "search_results": [
                {"sub_question": "SQ1", "title": "T1", "url": "https://t1.com", "content": "C1"}
            ]
        }
        res = writer_node(state)
        assert res["report"] == "Generated Report Text [1]"
