# 🧠 Multimodal AI Research Assistant Agent

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Gemini](https://img.shields.io/badge/Gemini-1.5_Pro-8E75B2.svg)](https://deepmind.google/technologies/gemini/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end single-agent multimodal research assistant that leverages **Gemini 1.5 Pro** as its core reasoning engine for complex visual grounding, chart interpretation, and structured/unstructured document analysis.

---

## 🌟 Key Features

- **🤖 Core Reasoning Engine**: Integrates Gemini 1.5 Pro for multimodal visual reasoning over images, diagrams, research PDFs, CSV datasets, and JSON text.
- **🎯 Visual Grounding**: Extracts spatial coordinates and overlays normalized `[ymin, xmin, ymax, xmax]` bounding boxes onto imagery and chart regions.
- **📑 Cross-Modal Document Parser**: Parses structured tabular data (CSVs, JSON) and unstructured text (PDF papers, markdown) with automated chunking.
- **⚡ Context Window Token Optimizer**: Real-time context window budget estimator and prompt compression pipeline maximizing Gemini's 2,000,000 token capacity.
- **💬 Streamlit Interactive Demonstration Interface**: Dark glassmorphism UI for multi-modal Q&A, bounding box visual inspections, document parsing, and Markdown research report generation.
- **🧪 Production Ready**: Includes unit tests (`pytest`), package installation (`setup.py`), sample research data, and GitHub Actions CI workflow.

---

## 📂 Project Architecture

```
multimodal_research_assistant/
├── .github/
│   └── workflows/
│       └── ci.yml                   # CI pipeline for automated testing
├── sample_data/                     # Sample datasets for instant evaluation
│   ├── sample_chart.png
│   ├── sample_research_paper.txt
│   └── sample_table.csv
├── src/                             # Core Python package
│   ├── __init__.py
│   ├── agent.py                     # MultimodalAgent orchestrator
│   ├── document_parser.py          # Structured/Unstructured document parser
│   ├── vision_processor.py         # Image processing & bounding box overlay
│   ├── prompt_pipeline.py          # Context window & prompt optimization
│   └── utils.py                     # Token estimation & markdown exporter
├── tests/                           # Pytest unit tests
│   ├── test_agent.py
│   ├── test_document_parser.py
│   ├── test_prompt_pipeline.py
│   └── test_vision_processor.py
├── app.py                           # Interactive Streamlit application
├── requirements.txt                 # Project dependencies
├── setup.py                         # Package setup file
└── README.md                        # Documentation
```

---

## 🚀 Quick Start Guide

### 1. Clone & Setup Environment

```bash
git clone https://github.com/ketaki003/Multimodal-AI-Research-Assistant-Agent.git
cd Multimodal-AI-Research-Assistant-Agent

# Create & activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Streamlit Application

```bash
streamlit run app.py
```

*Note: You can optionally enter your **Gemini API Key** in the sidebar for live inference, or test out-of-the-box using the built-in interactive reasoning engine!*

### 3. Run Unit Tests

```bash
pytest
```

---

## 🛠️ Tech Stack

- **Reasoning Engine**: Gemini 1.5 Pro (Google GenAI API)
- **Frontend**: Streamlit, Plotly, Custom CSS Glassmorphism
- **Computer Vision & Imaging**: Pillow (PIL), Matplotlib
- **Document Processing**: Pandas, PyPDF
- **Testing & CI**: Pytest, GitHub Actions

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
