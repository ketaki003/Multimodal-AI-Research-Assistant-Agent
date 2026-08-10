from typing import List, Dict, Any
from src.utils import estimate_tokens

DEFAULT_SYSTEM_PROMPT = """You are an advanced Multimodal AI Research Assistant Agent using Gemini 1.5 Pro as your core reasoning engine.
Your goal is to provide precise visual grounding, document analysis, and cross-modal reasoning over structured (CSV, JSON) and unstructured (Text, Images, Diagrams) data.

When analyzing imagery/charts:
1. Identify spatial regions and bounding box coordinates [ymin, xmin, ymax, xmax] normalized on a 0-1000 scale.
2. Extract key trends, numbers, anomalies, and insights.

When analyzing text/documents:
1. Provide concise executive summaries.
2. Answer queries with exact citations and structured bullet points.
"""

class PromptExecutionPipeline:
    """
    Manages prompt formatting, context window compression, and token limits.
    """

    def __init__(self, max_context_tokens: int = 128000):
        self.max_context_tokens = max_context_tokens

    def build_multimodal_prompt(self, user_query: str, doc_context: str = None, vision_meta: dict = None) -> str:
        """
        Assembles cross-modal prompt payload with context window optimization.
        """
        prompt = f"### User Research Query:\n{user_query}\n\n"

        if vision_meta:
            prompt += f"### Visual Media Input Metadata:\n- Image Dimensions: {vision_meta.get('width')}x{vision_meta.get('height')}\n- Aspect Ratio: {vision_meta.get('aspect_ratio')}\n\n"

        if doc_context:
            truncated_doc = self._optimize_context_window(doc_context)
            prompt += f"### Document Context:\n{truncated_doc}\n\n"

        prompt += "### Instruction:\nPlease analyze the above multimodal inputs and provide structured findings and visual grounding details."
        return prompt

    def _optimize_context_window(self, text: str) -> str:
        """
        Compresses and truncates document text if token limit is exceeded.
        """
        tokens = estimate_tokens(text)
        if tokens <= self.max_context_tokens:
            return text

        # Truncate text proportionally
        max_chars = self.max_context_tokens * 4
        return text[:max_chars] + "\n\n[Context Truncated for Token Optimization]"
