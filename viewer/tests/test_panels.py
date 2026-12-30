import pytest

from agml_viewer.panels import MAX_PANELS, ViewState, image_error, local_image

MD = {"type": "markdown", "title": "t", "text": "x"}


def test_show_replace_close():
    v, seen = ViewState(), []
    v.listeners.append(seen.append)
    assert v.show(MD) == {"ok": True, "panel": "p1"}
    v.show(MD)
    assert v.shown == ["p2"]
    assert v.show({**MD, "text": "new"}, replace="p1")["panel"] == "p1"
    assert [p["id"] for p in v.panels] == ["p1", "p2"] and v.panels[0]["text"] == "new" and v.shown == ["p1"]
    assert v.close("p1") and v.shown == ["p2"] and not v.close("p1")
    assert seen[-1] == {"shown": ["p2"], "panels": [{"id": "p2", **MD}]}


def test_unknown_replace_changes_nothing():
    v = ViewState()
    assert v.show(MD, replace="p9")["ok"] is False and v.panels == []


def test_oldest_panel_closes_past_the_limit():
    v = ViewState()
    for _ in range(MAX_PANELS):
        v.show(MD)
    assert v.arrange(["p1", "p2"]) is None
    assert v.show(MD)["closed"] == "p1" and v.shown[0] == "p2" and len(v.panels) == MAX_PANELS


def test_ids_are_not_reused_after_clear():
    v = ViewState()
    v.show(MD)
    v.clear()
    assert v.shown == [] and v.show(MD)["panel"] == "p2"


def test_chosen_panels_side_by_side():
    v = ViewState()
    for _ in range(4):
        v.show(MD)
    assert v.arrange(["p3", "p1", "p3"]) is None and v.shown == ["p3", "p1"]
    v.show(MD)                                              # a new panel joins panels standing side by side
    assert v.shown == ["p3", "p1", "p5"]
    v.show({**MD, "text": "new"}, replace="p1")
    assert v.shown == ["p3", "p1", "p5"]
    v.close("p3")
    assert v.shown == ["p1", "p5"]
    assert v.arrange(["p1", "p9"]) and v.arrange([]) and v.shown == ["p1", "p5"]
    v.arrange(["p4"])
    v.show(MD)                                              # and takes the place of a single one
    assert v.shown == ["p6"]


@pytest.mark.parametrize("src", [
    "https://evil.example/x.png?data=secret", "http://project-agml.github.io/a.webp",
    "https://project-agml.github.io@evil.example/a.webp", "//evil.example/a.png", "data:image/png;base64,AAAA",
    "secret.png", "sim/out/../../secret.png", "/etc/passwd", "sim/out/notes.txt", "sim/out/missing.png"])
def test_images_refused(repo, src):
    assert image_error(src, repo)


def test_images_allowed(repo):
    assert image_error("https://project-agml.github.io/img/agml/sample_images/a_sample.webp", repo) is None
    assert image_error("sim/out/plant.png", repo) is None
    assert local_image(str(repo / "sim/out/plant.png"), repo) == (repo / "sim/out/plant.png").resolve()


def test_link_out_of_sim_out_refused(repo):
    (repo / "sim/out/link.png").symlink_to(repo / "secret.png")
    assert local_image("sim/out/link.png", repo) is None
