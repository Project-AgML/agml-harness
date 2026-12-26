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


def test_a_skipped_fix_session_ends_the_fix_rounds_without_a_round():
    """25 Dec, run 6: the balance floor skipped fix4 and fix5, which were then checked and recorded as rounds of 0
    reviewed plants. A skip has its own status, and the fix loop stops on it before label moves on."""
    s = SCRIPT.read_text()
    assert re.search(r"^SKIPPED=3\b", s, re.M)
    assert s.count('skipped"; return "$SKIPPED"; }') == 2               # budget spent, balance at the floor
    loop = s[s.index('run_session "fix$k"'):]
    stop = loop.index('[ $? = "$SKIPPED" ] && {')
    assert stop < loop.index('label="fix$k"') and "break; }" in loop[stop:stop + 200]
    end = s[s.index("done\n", s.index('run_session "fix$k"')):]
    assert "agml_agent.rounds final" in end[:600]                        # the crop's library is the best round's


def test_the_reviewers_standard_is_on_and_recorded():
    """25 Dec: every organ-forms run reviewed without Helios's own plant because no launcher set REVIEW_ANCHOR."""
    s = SCRIPT.read_text()
    assert re.search(r'^export REVIEW_ANCHOR=\$\{REVIEW_ANCHOR:-1\}', s, re.M)
    assert "reviewer standard (REVIEW_ANCHOR) $REVIEW_ANCHOR" in s and 'tee -a "$RUN/traces/open_model.txt"' in s


def test_faults_that_stay_open_go_to_the_reader_after_each_round_review():
    s = SCRIPT.read_text()
    i = s.index("agml_agent.runs review-questions")
    assert 'agml_agent.runs fault-questions "$RUN" "$crop"' in s[i:i + 400]


def test_conversations_are_carried_and_the_cap_is_500k():
    s = SCRIPT.read_text()
    assert "CONTEXT_CAP=${CONTEXT_CAP:-500000}" in s and "CARRY=${CARRY:-1}" in s
    assert '--carry-in "$conv"' in s and '--carry-out "$conv"' in s and '"${carry[@]}"' in s
    assert 'conversation_${n}_${slug}_${role}.json' in s                 # one conversation per agent and crop


def test_the_stage_and_the_gap_questions_are_in_the_launcher():
    s = SCRIPT.read_text()
    assert "export LIBRARY_STAGE=${STAGE:-}" in s and "growth stage: %s" in s and "stage ${LIBRARY_STAGE:-not set}" in s
    assert 'agml_agent.runs gap-questions "$RUN" "$slug"' in s


def test_the_builder_gets_the_checklist_and_it_is_written_after_each_review():
    s = SCRIPT.read_text()
    assert 'agml_agent.checklist show "$RUN" "$crop"' in s and 'agml_agent.checklist write "$RUN" "$crop"' in s


def test_fix_rounds_after_a_pass_only_with_fix_after_pass_and_open_items():
    s = SCRIPT.read_text()
    assert "FIX_AFTER_PASS=${FIX_AFTER_PASS:-0}" in s
    assert '[ "$FIX_AFTER_PASS" = 1 ] && [ "$(checklist_open)" -gt 0 ] || break' in s
    assert "checklist_open() {" in s and "fix after a pass (FIX_AFTER_PASS)" in s
