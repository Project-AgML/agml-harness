"""launch_open.sh crop_lib: the crop's library is found under the species slug or a name below it (24 Dec, run 6)."""
import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/mcp_run/launch_open.sh"


def _crop_lib(run: Path, slug: str) -> str:
    fn = re.search(r"^crop_lib\(\) \{.*?^\}\n", SCRIPT.read_text(), re.S | re.M).group(0)
    out = subprocess.run(["bash", "-c", fn + "crop_lib"], env={"RUN": str(run), "slug": slug, "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_finds_a_library_named_below_the_species(tmp_path):
    (tmp_path / "library/poaceae/triticum_aestivum_subsp_aestivum").mkdir(parents=True)
    assert _crop_lib(tmp_path, "triticum_aestivum").endswith("poaceae/triticum_aestivum_subsp_aestivum")


def test_the_exact_name_comes_first_and_other_crops_are_not_found(tmp_path):
    for d in ("triticum_aestivum", "triticum_aestivum_subsp_aestivum", "triticum_durum"):
        (tmp_path / "library/poaceae" / d).mkdir(parents=True)
    assert _crop_lib(tmp_path, "triticum_aestivum").endswith("poaceae/triticum_aestivum")
    assert _crop_lib(tmp_path, "glycine_max") == ""
