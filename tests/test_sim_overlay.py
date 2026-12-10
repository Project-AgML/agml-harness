import importlib.util
import json
from pathlib import Path

from PIL import Image

spec = importlib.util.spec_from_file_location("overlay", Path(__file__).parents[1] / "sim" / "overlay.py")
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


def make_render(tmp_path: Path) -> Path:
    Image.new("RGB", (40, 30), (10, 120, 10)).save(tmp_path / "wheat_00000_rad.jpeg")
    coco = {
        "images": [{"id": 0, "file_name": "wheat_00000_rad.jpeg", "width": 40, "height": 30}],
        "categories": [{"id": 2, "name": "leaf"}, {"id": 5, "name": "pod"}],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 5, "bbox": [2, 2, 5, 8], "segmentation": [[2, 2, 7, 2, 7, 10, 2, 10]]},
            {"id": 2, "image_id": 0, "category_id": 5, "bbox": [20, 5, 4, 6], "segmentation": [[20, 5, 24, 5, 24, 11]]},
            {"id": 3, "image_id": 0, "category_id": 2, "bbox": [10, 10, 10, 10], "segmentation": {"counts": "x", "size": [30, 40]}},
        ],
    }
    p = tmp_path / "wheat_00000_masks.json"
    p.write_text(json.dumps(coco))
    return p


def test_counts_per_category(tmp_path):
    coco, cats, anns = overlay.load(make_render(tmp_path))
    assert overlay.counts(anns, cats) == {"pod": 2, "leaf": 1}


def test_finds_image_and_draws_side_by_side(tmp_path):
    f = make_render(tmp_path)
    coco, cats, anns = overlay.load(f)
    img = overlay.find_image(f, coco)
    assert img.name == "wheat_00000_rad.jpeg"
    side = overlay.draw(Image.open(img), anns, cats)
    assert side.size == (80, 30)
    assert side.getpixel((5, 5)) == Image.open(img).convert("RGB").getpixel((5, 5))  # left half untouched
    assert side.getpixel((40 + 4, 5)) != side.getpixel((4, 5))  # right half: the spike mask is drawn


def test_only_filters_drawing(tmp_path):
    f = make_render(tmp_path)
    coco, cats, anns = overlay.load(f)
    side = overlay.draw(Image.open(overlay.find_image(f, coco)), anns, cats, only={"leaf"})
    assert side.getpixel((40 + 4, 5)) == side.getpixel((4, 5))  # pod not drawn


def test_yolo_boxes_to_pixels_and_filter(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("5 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.1 0.1\n")
    assert overlay.yolo_boxes(p, 100, 50, cls=5) == [(5, [40.0, 15.0, 20.0, 20.0])]
    assert len(overlay.yolo_boxes(p, 100, 50)) == 2
    side = overlay.draw_yolo(Image.new("RGB", (100, 50)), overlay.yolo_boxes(p, 100, 50, cls=5))
    assert side.size == (200, 50) and side.getpixel((140, 25)) != (0, 0, 0)
