"""Views the model designs: what is refused, what the frame's page holds, and its lock."""
import json

import pytest

from agml_viewer import views


@pytest.mark.parametrize("html", [
    '<img src="https://evil.example/x.png">', "<script>fetch('//evil.example/a')</script>",
    "<script>location.href = '#'</script>", "<script>location = 'x'</script>", "<script>window.open('x')</script>",
    "<script>navigator.sendBeacon('x', 1)</script>", "<script>new WebSocket('x')</script>", "<base href='x'>",
    "<meta http-equiv='refresh' content='0;x'>", "<a href='file:/etc'>x</a>", "", "x" * (views.MAX_HTML + 1)])
def test_ways_out_are_refused(html):
    assert views.check(html)


def test_ordinary_views_pass():
    html = """<svg xmlns="http://www.w3.org/2000/svg"></svg><script>
    // plant.height per tiller
    const s = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    document.body.append(viewer.data.libraries["lib"].plants.length);
    </script><meta charset="utf-8">"""
    assert views.check(html) is None


def test_the_page_holds_the_data_safely_and_the_lock_is_strict(tmp_path):
    vid = views.save("<p>hi</p>", {"libraries": {"x": {"plants": [{"note": "</script><script>alert(1)</script>"}]}}},
                     {"libraries": {}}, tmp_path)
    page = views.page(tmp_path, vid, "dark")
    assert "</script><script>alert(1)" not in page and page.endswith("<p>hi</p>")
    blob = page.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(blob)
    assert data["id"] == vid and data["theme"] == "dark" and data["libraries"]["x"]["plants"][0]["note"].startswith("</script>")
    assert json.loads((tmp_path / vid / "inputs.json").read_text())["html_sha256"]
    for part in ("connect-src 'none'", "default-src 'none'", "form-action 'none'", "sandbox allow-scripts",
                 "frame-src 'none'", "worker-src 'none'"):
        assert part in views.CSP
    assert "allow-same-origin" not in views.CSP
    assert views.page(tmp_path, "../" + vid, "light") is None and views.page(tmp_path, "x", "light") is None
