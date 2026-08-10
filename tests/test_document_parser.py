import pytest
import os
from src.document_parser import DocumentParser

def test_parse_text():
    parser = DocumentParser()
    sample_path = os.path.join("sample_data", "sample_research_paper.txt")
    res = parser.parse_file(sample_path)
    assert res["type"] == "unstructured_text"
    assert "Abstract" in res["content"]

def test_parse_csv():
    parser = DocumentParser()
    sample_path = os.path.join("sample_data", "sample_table.csv")
    res = parser.parse_file(sample_path)
    assert res["type"] == "structured_tabular"
    assert len(res["columns"]) > 0
