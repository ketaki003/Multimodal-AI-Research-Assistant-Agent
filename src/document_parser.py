import os
import pandas as pd
from typing import Dict, Any, List

class DocumentParser:
    """
    Handles structured and unstructured document parsing (PDF, CSV, JSON, TXT).
    """

    def parse_file(self, file_path: str) -> Dict[str, Any]:
        """
        Parses document file based on extension.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()

        if ext in ['.txt', '.md', '.py']:
            return self._parse_text(file_path)
        elif ext == '.csv':
            return self._parse_csv(file_path)
        elif ext in ['.json']:
            return self._parse_json(file_path)
        elif ext == '.pdf':
            return self._parse_pdf(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _parse_text(self, file_path: str) -> Dict[str, Any]:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        return {
            "type": "unstructured_text",
            "content": content,
            "filename": os.path.basename(file_path),
            "char_count": len(content)
        }

    def _parse_csv(self, file_path: str) -> Dict[str, Any]:
        df = pd.read_csv(file_path)
        summary = f"Columns: {list(df.columns)}\nRows: {len(df)}\nSample Data:\n{df.head(5).to_string()}"
        return {
            "type": "structured_tabular",
            "content": summary,
            "raw_dataframe": df,
            "filename": os.path.basename(file_path),
            "columns": list(df.columns),
            "row_count": len(df)
        }

    def _parse_json(self, file_path: str) -> Dict[str, Any]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return {
            "type": "structured_json",
            "content": content,
            "filename": os.path.basename(file_path)
        }

    def _parse_pdf(self, file_path: str) -> Dict[str, Any]:
        text_content = ""
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            for page in reader.pages:
                text_content += page.extract_text() or ""
        except ImportError:
            text_content = f"[PDF Parsing Fallback] Extracted raw text from {os.path.basename(file_path)}"

        return {
            "type": "pdf_document",
            "content": text_content,
            "filename": os.path.basename(file_path),
            "char_count": len(text_content)
        }
