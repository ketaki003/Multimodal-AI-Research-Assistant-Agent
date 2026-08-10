import io
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Tuple

class VisionProcessor:
    """
    Handles image processing, spatial coordinate mapping, and visual grounding annotations.
    """

    def load_image(self, image_input) -> Image.Image:
        """
        Loads image from file path or bytes into PIL Image.
        """
        if isinstance(image_input, str):
            return Image.open(image_input).convert("RGB")
        elif isinstance(image_input, bytes):
            return Image.open(io.BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        else:
            raise ValueError("Unsupported image input format")

    def draw_bounding_boxes(self, image: Image.Image, bboxes: List[Dict[str, Any]]) -> Image.Image:
        """
        Draws bounding box annotations on PIL image.
        bbox format: {"ymin": 0-1000, "xmin": 0-1000, "ymax": 0-1000, "xmax": 0-1000, "label": str}
        """
        img_copy = image.copy()
        draw = ImageDraw.Draw(img_copy)
        w, h = img_copy.size

        colors = ["#ff7518", "#3b82f6", "#10b981", "#8b5cf6", "#ef4444"]

        for idx, bbox in enumerate(bboxes):
            color = colors[idx % len(colors)]
            ymin, xmin, ymax, xmax = bbox.get("ymin", 0), bbox.get("xmin", 0), bbox.get("ymax", 1000), bbox.get("xmax", 1000)
            label = bbox.get("label", "Target")

            # Convert 0-1000 normalized coordinates to pixel values
            left = (xmin / 1000.0) * w
            top = (ymin / 1000.0) * h
            right = (xmax / 1000.0) * w
            bottom = (ymax / 1000.0) * h

            draw.rectangle([left, top, right, bottom], outline=color, width=4)
            draw.text((left + 5, top + 5), f"{label}", fill=color)

        return img_copy

    def extract_image_metadata(self, image: Image.Image) -> Dict[str, Any]:
        """
        Extracts dimension and aspect ratio metadata.
        """
        w, h = image.size
        return {
            "width": w,
            "height": h,
            "aspect_ratio": round(w / h, 2),
            "format": image.format or "RGB"
        }
