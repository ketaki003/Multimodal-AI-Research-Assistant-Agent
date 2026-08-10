from setuptools import setup, find_packages

setup(
    name="multimodal_ai_research_assistant",
    version="1.0.0",
    description="Multimodal AI Research Assistant Agent leveraging Gemini 1.5 Pro reasoning engine",
    author="Ketaki Khanvilkar",
    packages=find_packages(),
    install_requires=[
        "streamlit",
        "pillow",
        "pandas",
        "numpy",
        "matplotlib",
        "pypdf"
    ],
    python_requires=">=3.8",
)
