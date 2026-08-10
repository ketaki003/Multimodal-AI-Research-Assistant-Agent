import pytest
import os
from PIL import Image
from src.vision_processor import VisionProcessor

def test_load_and_annotate_image():
    processor = VisionProcessor()
    sample_img_path = os.path.join("sample_data", "sample_chart.png")
    img = processor.load_image(sample_img_path)
    assert isinstance(img, Image.Image)

    meta = processor.extract_image_metadata(img)
    assert meta["width"] > 0
    assert meta["height"] > 0

    annotated = processor.draw_bounding_boxes(img, [{"label": "Test Box", "ymin": 100, "xmin": 100, "ymax": 500, "xmax": 500}])
    assert isinstance(annotated, Image.Image)
