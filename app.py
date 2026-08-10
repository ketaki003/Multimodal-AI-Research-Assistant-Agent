import streamlit as st
from PIL import Image
import os
import pandas as pd

from src.agent import MultimodalAgent
from src.vision_processor import VisionProcessor
from src.document_parser import DocumentParser
from src.utils import format_markdown_report, estimate_tokens

# Streamlit Page Config
st.set_page_config(
    page_title="Multimodal AI Research Assistant Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling - Glassmorphism Dark Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
    
    .stApp {
        background: linear-gradient(135deg, #090d16 0%, #111827 50%, #1e1b4b 100%);
        color: #f3f4f6;
    }
    
    .header-card {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.25);
        backdrop-filter: blur(12px);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-bottom: 24px;
    }
    
    .header-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #60a5fa;
        margin-bottom: 6px;
    }

    .sub-title {
        font-size: 1.05rem;
        color: #9ca3af;
    }

    .metric-box {
        background: rgba(31, 41, 55, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }

    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #a78bfa;
    }

    .stButton>button {
        background: linear-gradient(90deg, #2563eb 0%, #7c3aed 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
    }
</style>
""", unsafe_allow_headers=True)

# Sidebar
st.sidebar.title("⚙️ Model & API Settings")
api_key = st.sidebar.text_input("Gemini API Key (Optional)", type="password", help="Enter your Gemini API Key to enable live Gemini 1.5 Pro inference. Leave blank for demo mode.")
model_choice = st.sidebar.selectbox("Core Reasoning Engine", ["gemini-1.5-pro", "gemini-1.5-flash"])

st.sidebar.markdown("---")
st.sidebar.markdown("### 📁 Load Sample Data")
use_sample_img = st.sidebar.checkbox("Load Sample Accuracy Chart", value=False)
use_sample_doc = st.sidebar.checkbox("Load Sample Paper Abstract", value=False)

# Initialize Agent & Helpers
agent = MultimodalAgent(api_key=api_key if api_key else None, model_name=model_choice)
vision_proc = VisionProcessor()
doc_parser = DocumentParser()

# Header
st.markdown("""
<div class="header-card">
    <div class="header-title">🧠 Multimodal AI Research Assistant Agent</div>
    <div class="sub-title">Gemini 1.5 Pro Reasoning Engine • Visual Grounding • Cross-Modal Context Optimization</div>
</div>
""", unsafe_allow_headers=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "💬 Multimodal Reasoning & Q&A",
    "🎯 Visual Grounding Inspector",
    "📑 Document Analysis & Extraction",
    "⚡ Context Window & Prompt Debugger"
])

# TAB 1: REASONING & QA
with tab1:
    col_input, col_output = st.columns([1, 1])

    with col_input:
        st.subheader("📥 Input Payload")
        user_query = st.text_area("Research Query / Prompt", "Analyze the trends in the provided chart and summarize key findings from the document.", height=100)

        st.markdown("#### 📷 Image / Visual Input")
        uploaded_img = st.file_uploader("Upload Image/Diagram (PNG, JPG, WEBP)", type=["png", "jpg", "jpeg", "webp"])

        img_to_process = None
        if uploaded_img:
            img_to_process = Image.open(uploaded_img)
            st.image(img_to_process, caption="Uploaded Image", use_column_width=True)
        elif use_sample_img:
            img_to_process = Image.open("sample_data/sample_chart.png")
            st.image(img_to_process, caption="Sample Chart", use_column_width=True)

        st.markdown("#### 📄 Document Input")
        uploaded_doc = st.file_uploader("Upload Research Paper / Dataset (PDF, CSV, TXT, JSON)", type=["pdf", "csv", "txt", "json"])

        doc_path_to_process = None
        if uploaded_doc:
            os.makedirs("temp_uploads", exist_ok=True)
            doc_path_to_process = os.path.join("temp_uploads", uploaded_doc.name)
            with open(doc_path_to_process, "wb") as f:
                f.write(uploaded_doc.getbuffer())
            st.info(f"Loaded: {uploaded_doc.name}")
        elif use_sample_doc:
            doc_path_to_process = "sample_data/sample_research_paper.txt"
            st.info("Loaded: Sample Paper Abstract")

        execute_btn = st.button("🚀 Execute Multimodal Pipeline")

    with col_output:
        st.subheader("📤 Agent Reasoning Output")
        if execute_btn or 'last_result' in st.session_state:
            if execute_btn:
                with st.spinner("Processing cross-modal payload..."):
                    result = agent.process_query(user_query, image_input=img_to_process, document_path=doc_path_to_process)
                    st.session_state['last_result'] = result
                    st.session_state['last_query'] = user_query
            else:
                result = st.session_state['last_result']
                user_query = st.session_state['last_query']

            st.markdown(f"#### 🧠 Summary ({result['model_used']})")
            st.write(result['summary'])

            st.markdown("#### 🔍 Key Findings")
            for item in result['key_findings']:
                st.markdown(f"- {item}")

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="color: #9ca3af; font-size: 0.85rem;">Estimated Context Tokens</div>
                    <div class="metric-val">{result['estimated_tokens']}</div>
                </div>
                """, unsafe_allow_headers=True)
            with m2:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="color: #9ca3af; font-size: 0.85rem;">Visual Grounding Boxes</div>
                    <div class="metric-val">{len(result.get('bounding_boxes', []))}</div>
                </div>
                """, unsafe_allow_headers=True)

            report_md = format_markdown_report(user_query, result)
            st.download_button("📥 Download Markdown Research Report", report_md, file_name="multimodal_research_report.md")

# TAB 2: VISUAL GROUNDING
with tab2:
    st.subheader("Visual Grounding & Spatial Coordinates Inspector")
    st.markdown("Ground object/chart regions into normalized `[ymin, xmin, ymax, xmax]` coordinate bounding boxes.")

    target_img = img_to_process if img_to_process else Image.open("sample_data/sample_chart.png")
    c_img1, c_img2 = st.columns(2)

    with c_img1:
        st.markdown("#### Original Media")
        st.image(target_img, use_column_width=True)

    with c_img2:
        st.markdown("#### Grounded Bounding Boxes")
        sample_boxes = [
            {"label": "Multimodal Curve", "ymin": 200, "xmin": 150, "ymax": 800, "xmax": 850},
            {"label": "Baseline Curve", "ymin": 450, "xmin": 150, "ymax": 850, "xmax": 850}
        ]
        annotated_img = vision_proc.draw_bounding_boxes(target_img, sample_boxes)
        st.image(annotated_img, use_column_width=True)

        st.json(sample_boxes)

# TAB 3: DOCUMENT ANALYSIS
with tab3:
    st.subheader("Structured & Unstructured Document Parsing")
    doc_target = doc_path_to_process if doc_path_to_process else "sample_data/sample_table.csv"
    
    parsed_res = doc_parser.parse_file(doc_target)
    st.markdown(f"**Filename:** `{parsed_res['filename']}` | **Type:** `{parsed_res['type']}`")
    
    if "raw_dataframe" in parsed_res:
        st.dataframe(parsed_res["raw_dataframe"], use_container_width=True)
    else:
        st.text_area("Extracted Document Content", parsed_res["content"], height=300)

# TAB 4: CONTEXT WINDOW DEBUGGER
with tab4:
    st.subheader("Cross-Modal Context Window Token Optimizer")
    st.markdown("""
    Gemini 1.5 Pro features a **2,000,000 token context window**. This pipeline dynamically calculates token overhead and compresses prompt payloads.
    """)

    sample_prompt = agent.prompt_pipeline.build_multimodal_prompt(user_query, doc_context="Sample context content", vision_meta={"width": 800, "height": 600, "aspect_ratio": 1.33})
    
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Prompt Pipeline Payload")
        st.code(sample_prompt, language="markdown")
    with t2:
        st.markdown("#### Context Window Allocation")
        t_count = estimate_tokens(sample_prompt)
        st.progress(min(1.0, t_count / 128000))
        st.write(f"Estimated Prompt Tokens: **{t_count}** / 128,000 (Target Window)")
