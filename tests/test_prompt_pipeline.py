import pytest
from src.prompt_pipeline import PromptExecutionPipeline

def test_prompt_building():
    pipeline = PromptExecutionPipeline(max_context_tokens=100)
    prompt = pipeline.build_multimodal_prompt("What is the accuracy?", doc_context="Sample text context", vision_meta={"width": 800, "height": 600, "aspect_ratio": 1.33})
    assert "What is the accuracy?" in prompt
    assert "Dimensions" in prompt

def test_context_window_truncation():
    pipeline = PromptExecutionPipeline(max_context_tokens=10)
    long_text = "A" * 1000
    truncated = pipeline._optimize_context_window(long_text)
    assert "[Context Truncated for Token Optimization]" in truncated
