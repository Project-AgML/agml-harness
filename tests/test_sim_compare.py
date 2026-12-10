import importlib.util
import json
from pathlib import Path

from PIL import Image

spec = importlib.util.spec_from_file_location("compare", Path(__file__).parents[1] / "sim" / "compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def test_render_counts_target_class_only(tmp_path):
    (tmp_path / "wheat_0000_boxes.txt").write_text("5 0.5 0.5 0.1 0.1\n2 0.2 0.2 0.3 0.3\n5 0.1 0.1 0.05 0.05\n\n")
    Image.new("RGB", (8, 8)).save(tmp_path / "wheat_0000_rad.jpeg")
    Image.new("RGB", (8, 8)).save(tmp_path / "wheat_0001_rad.jpeg")  # no boxes file: 0 heads
    assert [(p.name, h) for p, h in compare.renders(tmp_path)] == [("wheat_0000_rad.jpeg", 2), ("wheat_0001_rad.jpeg", 0)]


def test_real_counts_from_coco_and_grid(tmp_path):
    imgs = tmp_path / "images"
    imgs.mkdir()
    for n in ("a.png", "b.png"):
        Image.new("RGB", (8, 8)).save(imgs / n)
    coco = {"images": [{"id": 1, "file_name": "a.png"}, {"id": 2, "file_name": "b.png"}, {"id": 3, "file_name": "c.png"}],
            "annotations": [{"image_id": 1}, {"image_id": 1}, {"image_id": 3}]}
    (tmp_path / "annotations.json").write_text(json.dumps(coco))
    items = compare.real(imgs)
    assert [(p.name, h) for p, h in items] == [("a.png", 2), ("b.png", 0)]
    g = compare.grid([items, items[:1]], size=10, cols=5)
    assert g.size == (50, 20)
    assert "median 1.0" in compare.summary("real", items)


def test_pyhelios_naming_and_class(tmp_path):
    Image.new("RGB", (8, 8)).save(tmp_path / "cam_img_0000.jpeg")
    Image.new("RGB", (8, 8)).save(tmp_path / "cam_img_0000_depth.jpeg")
    (tmp_path / "cam_img_0000.txt").write_text("0 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n1 0.3 0.3 0.1 0.1\n")
    got = compare.renders(tmp_path, "cam_*[0-9].jpeg", cls=0)
    assert [(p.name, h) for p, h in got] == [("cam_img_0000.jpeg", 2)]
