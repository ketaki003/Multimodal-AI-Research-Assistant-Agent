import pytest
import os
from src.agent import MultimodalAgent

def test_agent_processing():
    agent = MultimodalAgent()
    sample_doc = os.path.join("sample_data", "sample_research_paper.txt")
    sample_img = os.path.join("sample_data", "sample_chart.png")

    res = agent.process_query(
        query="Summarize paper and analyze visual trend",
        image_input=sample_img,
        document_path=sample_doc
    )

    assert "summary" in res
    assert len(res["key_findings"]) > 0
    assert res["estimated_tokens"] > 0
