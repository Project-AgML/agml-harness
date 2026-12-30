import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helios"))
import glb  # noqa: E402

QUAD = [[0, 0, 0], [1, 0, 0], [1, 0, 2], [0, 0, 2]]
TRI = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


def read(path):
    b = path.read_bytes()
    magic, version, size = struct.unpack("<4sII", b[:12])
    assert (magic, version, size) == (b"glTF", 2, len(b))
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def array(doc, blob, i):
    a = doc["accessors"][i]
    v = doc["bufferViews"][a["bufferView"]]
    t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    assert v["byteOffset"] % 4 == 0
    return np.frombuffer(blob, t, a["count"] * width, v["byteOffset"]).reshape(-1, width)


def test_triangles_of_mixed_polygons():
    assert sorted(map(tuple, glb.triangles(np.array([4, 3, 4])).tolist())) == \
        [(0, 1, 2), (0, 2, 3), (4, 5, 6), (7, 8, 9), (7, 9, 10)]


def test_one_node_per_organ_with_colours(tmp_path):
    f = tmp_path / "a.glb"
    part = {"texture": None, "colors": [[1, 0.5, 0]]}
    glb.write(f, [{"organ": "leaf", "vertices": QUAD, "counts": [4], **part},
                  {"organ": "stem", "vertices": TRI, "counts": [3], **part},
                  {"organ": "empty", "vertices": [], "counts": [], "texture": None, "colors": []}], {"plant": 3})
    doc, blob = read(f)
    assert [n["name"] for n in doc["nodes"]] == ["plant", "leaf", "stem"] and doc["asset"]["extras"] == {"plant": 3}
    assert doc["nodes"][1]["extras"] == {"organ": "leaf"} and "images" not in doc
    p = doc["meshes"][0]["primitives"][0]
    assert array(doc, blob, p["attributes"]["POSITION"]).tolist() == QUAD
    assert array(doc, blob, p["indices"]).ravel().tolist() == [0, 1, 2, 0, 2, 3]
    c = array(doc, blob, p["attributes"]["COLOR_0"])[0] / 65535
    assert c == pytest.approx([1, 0.2140, 0, 1], abs=1e-3)


def test_textures_full_and_outline_only(tmp_path):
    png = tmp_path / "leaf.png"
    Image.new("RGBA", (2, 2), (10, 200, 30, 0)).save(png)
    uv = [[0, 0], [1, 0], [1, 1], [0, 1]]
    part = {"organ": "leaf", "vertices": QUAD, "counts": [4], "colors": [[0, 1, 0]], "texture": png, "uv": uv}
    glb.write(tmp_path / "a.glb", [{**part, "mask": False}, {**part, "mask": True}, {**part, "mask": True}])
    doc, blob = read(tmp_path / "a.glb")
    full, outline, again = doc["meshes"][0]["primitives"]
    assert "COLOR_0" not in full["attributes"] and "COLOR_0" in outline["attributes"]
    assert outline["material"] == again["material"] != full["material"] and len(doc["images"]) == 2
    assert array(doc, blob, full["attributes"]["TEXCOORD_0"]).tolist() == [[0, 1], [1, 1], [1, 0], [0, 0]]
    colours = []
    for im in doc["images"]:
        v = doc["bufferViews"][im["bufferView"]]
        colours.append(Image.open(io.BytesIO(blob[v["byteOffset"]:v["byteOffset"] + v["byteLength"]])).getpixel((0, 0)))
    assert colours == [(10, 200, 30, 0), (255, 255, 255, 0)]
    assert all(m["alphaMode"] == "MASK" for m in doc["materials"])


def test_a_plant_without_geometry_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        glb.write(tmp_path / "a.glb", [])
