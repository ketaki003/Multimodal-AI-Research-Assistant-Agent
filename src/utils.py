import base64
import io
from PIL import Image

def encode_image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """
    Encodes PIL Image object to base64 string.
    """
    buffered = io.BytesIO()
    image.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def estimate_tokens(text: str) -> int:
    """
    Estimates token count for given text string (approx 4 characters per token).
    """
    if not text:
        return 0
    return max(1, len(text) // 4)

def format_markdown_report(query: str, reasoning_result: dict) -> str:
    """
    Formats multimodal reasoning output into a clean Markdown report.
    """
    report = f"""# 📑 Multimodal Research Assistant Report

### 🎯 Query:
{query}

### 🧠 Executive Summary:
{reasoning_result.get('summary', 'N/A')}

### 🔍 Key Findings & Grounding Details:
"""
    for idx, detail in enumerate(reasoning_result.get('key_findings', []), 1):
        report += f"{idx}. {detail}\n"

    if 'bounding_boxes' in reasoning_result and reasoning_result['bounding_boxes']:
        report += "\n### 📍 Visual Grounding Coordinates:\n"
        for bbox in reasoning_result['bounding_boxes']:
            report += f"- **Label**: `{bbox.get('label')}` | **Box**: `[ymin: {bbox.get('ymin')}, xmin: {bbox.get('xmin')}, ymax: {bbox.get('ymax')}, xmax: {bbox.get('xmax')}]`\n"

    report += f"\n---\n*Context Tokens Used: approx. {reasoning_result.get('estimated_tokens', 'N/A')} tokens*"
    return report
