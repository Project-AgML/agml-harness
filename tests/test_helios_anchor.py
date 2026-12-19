"""The reviewer's anchor takes Helios's own build parameters from Helios's source: count parameters at their declared
maximum, nothing named by crop. A fake source tree here; the real one gives wheat tiller_count 4, rice 18, sorghum 6,
soybean none (checked 19 Dec)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "library"))
import helios_anchor as ha  # noqa: E402


def _src(tmp_path):
    (tmp_path / "src").mkdir(); (tmp_path / "include").mkdir()
    (tmp_path / "src/PlantLibrary.cpp").write_text(
        'registerPlantModelBuildParameters("grass", {grass_tillers, grass_angle}, Other::decls());\n'
        'registerPlantModelBuildParameters("bean", {});\n')
    (tmp_path / "src/Internal.h").write_text(
        'inline constexpr BuildParameterDeclaration grass_tillers{"tiller_count", 0.f, 7.f, true, "tillers"};\n'
        'inline constexpr BuildParameterDeclaration grass_angle{"leaf_angle", 10.f, 80.f, false, "angle"};\n')
    return tmp_path


def test_count_parameters_at_their_maximum_the_rest_left_to_helios(tmp_path):
    src = _src(tmp_path)
    assert ha.declarations("grass", src) == {"tiller_count": (0.0, 7.0, True), "leaf_angle": (10.0, 80.0, False)}
    assert ha.anchor_parameters("grass", src) == {"tiller_count": 7}
    assert ha.anchor_parameters("bean", src) == {} and ha.anchor_parameters("unknown", src) == {}


def test_the_real_helios_source_when_present():
    if not (ha.PA_SRC / "src/PlantLibrary.cpp").exists():
        return
    assert ha.anchor_parameters("wheat") == {"tiller_count": 4}
