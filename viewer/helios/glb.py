"""Write a plant as a GLB file (binary glTF 2.0): one node per organ, so a viewer can colour, hide and name organs.
Needs only numpy and Pillow. Opens in the viewer, in desktop F3D and in any glTF program.

Helios is z-up in metres and glTF y-up in metres: the root node turns the plant, the coordinates stay Helios's.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

TEXTURE_MAX = 1024     # px: larger leaf textures are scaled down
FLOAT, UINT32, UINT16 = 5126, 5125, 5123


def triangles(counts: np.ndarray) -> np.ndarray:
    """Vertex indices of the triangles (a fan per polygon) of polygons with `counts` vertices stored one after the
    other: a patch gives two triangles, a triangle one."""
    counts = np.asarray(counts, np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    out = []
    for c in np.unique(counts):
        s = starts[counts == c]
        out += [np.stack([s, s + k, s + k + 1], 1) for k in range(1, c - 1)]
    return np.concatenate(out).astype(np.uint32) if out else np.empty((0, 3), np.uint32)


def linear(srgb: np.ndarray) -> np.ndarray:
    """glTF vertex colours are linear; Helios's are display (sRGB) values."""
    c = np.clip(np.asarray(srgb, float), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def texture_png(path: Path, mask: bool) -> bytes:
    """The texture as PNG. mask: only its transparency is used (Helios colours the surface itself), so the picture
    becomes white."""
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    im.thumbnail((TEXTURE_MAX, TEXTURE_MAX))
    if mask:
        white = Image.new("RGBA", im.size, (255, 255, 255, 0))
        white.putalpha(im.getchannel("A"))
        im = white
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def write(path: Path, groups: list[dict], extras: dict | None = None) -> None:
    """groups: {organ, vertices (V,3), counts (vertices of each polygon), colors (polygons,3; sRGB 0-1),
    texture (path or None), mask (bool), uv (V,2; Helios's, v up)}. Groups of one organ become one node."""
    blob = bytearray()
    views, accessors, images, textures, materials, meshes = [], [], [], [], [], []
    nodes = [{"name": "plant", "rotation": [-(0.5 ** 0.5), 0, 0, 0.5 ** 0.5], "children": []}]

    def view(data: bytes, target: int | None = None) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data),
                      **({"target": target} if target else {})})
        blob.extend(data)
        return len(views) - 1

    def accessor(a: np.ndarray, ctype: int, kind: str, target: int, **kw) -> int:
        accessors.append({"bufferView": view(a.tobytes(), target), "componentType": ctype, "count": len(a),
                          "type": kind, **kw})
        return len(accessors) - 1

    made: dict = {}

    def material(texture, mask: bool) -> int:
        key = (str(texture), mask) if texture else None
        if key not in made:
            m = {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.9}, "doubleSided": True}
            if texture:
                images.append({"bufferView": view(texture_png(Path(texture), mask)), "mimeType": "image/png"})
                textures.append({"source": len(images) - 1})
                m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(textures) - 1}
                m.update(alphaMode="MASK", alphaCutoff=0.5)
            materials.append(m)
            made[key] = len(materials) - 1
        return made[key]

    by_organ: dict = {}
    for g in groups:
        if len(g["counts"]):
            by_organ.setdefault(g["organ"], []).append(g)
    for organ, parts in by_organ.items():
        prims = []
        for g in parts:
            v = np.asarray(g["vertices"], np.float32).reshape(-1, 3)
            counts = np.asarray(g["counts"], np.int64)
            attr = {"POSITION": accessor(v, FLOAT, "VEC3", 34962, min=v.min(0).tolist(), max=v.max(0).tolist())}
            if not g.get("texture") or g.get("mask"):      # a full texture brings its own colours
                rgba = np.ones((len(counts), 4))
                rgba[:, :3] = linear(g["colors"])
                c = np.repeat(np.round(rgba * 65535).astype(np.uint16), counts, axis=0)
                attr["COLOR_0"] = accessor(c, UINT16, "VEC4", 34962, normalized=True)
            if g.get("texture"):
                uv = np.array(g["uv"], np.float32).reshape(-1, 2)
                uv[:, 1] = 1 - uv[:, 1]                    # glTF's v runs down
                attr["TEXCOORD_0"] = accessor(uv, FLOAT, "VEC2", 34962)
            prims.append({"attributes": attr, "material": material(g.get("texture"), bool(g.get("mask"))),
                          "indices": accessor(triangles(counts).reshape(-1), UINT32, "SCALAR", 34963)})
        meshes.append({"name": organ, "primitives": prims})
        nodes.append({"name": organ, "mesh": len(meshes) - 1, "extras": {"organ": organ}})
        nodes[0]["children"].append(len(nodes) - 1)
    blob.extend(b"\0" * (-len(blob) % 4))
    doc = {"asset": {"version": "2.0", "generator": "agml-viewer", "extras": extras or {}}, "scene": 0,
           "scenes": [{"nodes": [0]}], "nodes": nodes, "meshes": meshes, "materials": materials,
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
           **({"images": images, "textures": textures} if images else {})}
    if not nodes[0]["children"]:
        raise ValueError("the plant has no geometry")
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


# ---------------------------------------------------------------------------------------------------- reading

COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def srgb(lin: np.ndarray) -> np.ndarray:
    """The inverse of linear(): glTF's linear colours back to display (sRGB) values, as Helios keeps them."""
    c = np.clip(np.asarray(lin, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.array(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def read(path: Path) -> list[dict]:
    """A GLB's triangles, part by part, in Helios's frame (z up, metres): {organ, vertices (V,3), faces (F,3),
    colors (V,3) display values or None, uv (V,2; v up) or None, texture (PNG bytes) or None, mask (bool: the texture
    gives only the outline, the colours colour it)}. Node transforms are applied, then glTF's y-up is turned to z-up,
    so a file written by write() comes back as it was given."""
    data = Path(path).read_bytes()
    magic, _, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"{path} is not a GLB file")
    n, kind = struct.unpack_from("<I4s", data, 12)
    doc = json.loads(data[20:20 + n])
    off = 20 + n
    bin_ = b""
    if off < len(data):
        m, kind = struct.unpack_from("<I4s", data, off)
        bin_ = data[off + 8:off + 8 + m]

    def view_bytes(i: int) -> bytes:
        v = doc["bufferViews"][i]
        return bin_[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]

    def acc(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        dt, k = np.dtype(COMPONENTS[a["componentType"]]), SIZES[a["type"]]
        stride = v.get("byteStride") or dt.itemsize * k
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.frombuffer(bin_, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * k, offset=start)
        out = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * k), (stride, 1)).copy()
        out = out.view(dt).reshape(a["count"], k).astype(np.float64 if dt.kind == "f" or a.get("normalized") else np.int64)
        if a.get("normalized") and dt.kind in "ui":
            out = out / np.iinfo(dt).max
        return out

    up = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)   # y-up to z-up
    parts = []

    def walk(i: int, parent: np.ndarray, organ: str | None) -> None:
        node = doc["nodes"][i]
        m = parent @ _matrix(node)
        organ = (node.get("extras") or {}).get("organ") or (node.get("name") if "mesh" in node else None) or organ
        if "mesh" in node:
            for p in doc["meshes"][node["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                v = acc(p["attributes"]["POSITION"])
                v = (up @ m @ np.c_[v, np.ones(len(v))].T).T[:, :3]
                faces = acc(p["indices"]).reshape(-1, 3) if "indices" in p else np.arange(len(v)).reshape(-1, 3)
                col = acc(p["attributes"]["COLOR_0"])[:, :3] if "COLOR_0" in p["attributes"] else None
                mat = doc.get("materials", [{}])[p["material"]] if "material" in p else {}
                tex = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
                png = view_bytes(doc["images"][doc["textures"][tex["index"]]["source"]]["bufferView"]) if tex else None
                uv = acc(p["attributes"]["TEXCOORD_0"]) if tex and "TEXCOORD_0" in p["attributes"] else None
                if uv is not None:
                    uv[:, 1] = 1 - uv[:, 1]                       # back to Helios's v, which runs up
                parts.append({"organ": organ or "other", "vertices": v, "faces": faces,
                              "colors": srgb(col) if col is not None else None, "uv": uv,
                              "texture": png if uv is not None else None,
                              "mask": bool(png is not None and col is not None and mat.get("alphaMode") == "MASK")})
        for c in node.get("children", []):
            walk(c, m, organ)

    for i in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(i, np.eye(4), None)
    return parts
