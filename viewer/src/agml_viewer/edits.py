"""Edited plants: a library plant with some of its targets or organ forms changed, rebuilt as scratch.

An edit never changes its library (user, 27 Dec): the library folder is only read. Each edit is a folder
sim/out/viewer/edits/<id>/ with

    edit.json    what was asked (the user's words), the library and plant, the changes, the new record the plant is
                 built from, the original record's sha256 and the sha256 of the library's plants.jsonl and
                 manifest.yaml when the edit was made
    plant.glb    the edited plant, built by the library's own build file (helios/export_plant.py --edit)
    plant.json   what it was made from (as for a library plant's mesh); written last, so its presence means done

An edit may also override Helios's own shoot settings (`helios`: {shoot type: {setting path: value}}, from the
settings the plant's mesh recorded, helios/export_plant.py). Those bypass the card and the build file; edit.json says
so in its notes.

Edits stay scratch until saved into a custom library version (versions.py, 29 Dec): the library an edit was made
from is never changed. An edit may change the whole plant (every stage) or, in a staged library, chosen stages only
(the record's stage_overrides); `stage` is the stage its mesh is built at to be shown."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import yaml

from agml_agent import helios_tools as ht
from agml_viewer.plants import RUNNING, Plants, organ_forms

# what a plant's build works out from its targets and forms (not inputs): left out of an edited record whose targets
# or forms changed, so the rebuilt plant is not reported as differing from values that no longer apply
DERIVED = ("settings", "height_knob", "measured", "extra", "structure", "helios_share", "aimed", "sharpest_turn")
EDIT_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
EXPORT = Path(__file__).resolve().parents[2] / "helios/export_plant.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Edits:
    def __init__(self, plants: Plants):
        self.plants = plants
        self.root = plants.root
        self.dir = self.root / "sim/out/viewer/edits"
        self.job: dict[str, str] = {}
        self.error: dict[str, str] = {}
        self.session: list[str] = []      # the edits made since the viewer started: scratch, gone when it stops

    # ---- making an edit

    def make(self, library: str, plant: int, asked: str, targets: dict | None = None,
             forms: dict | None = None, helios: dict | None = None, stages: list[int] | None = None,
             stage: int | None = None) -> dict:
        """Check the changes against the plant's record and its card, and write the edit (nothing is built yet).
        targets: {trait: value} for traits the plant has a target for (card units); forms: {"<organ>.<aspect>":
        form_id} from the card's organ forms; helios: {shoot type: {setting: value}}, Helios's own settings as the
        plant's mesh recorded them (helios_settings).
        stages (a library grown through growth stages): None changes the whole plant (its targets, forms and Helios
        settings, so every stage, the same plant growing); a list of BBCH stages keeps the change at those stages only
        (the record's stage_overrides), the plant's height knob staying as calibrated without it.
        stage: the BBCH stage the edited plant is built at to be shown (default: the last).
        Returns {ok, edit, changes, notes} or {ok: False, error}."""
        targets, forms, helios = dict(targets or {}), dict(forms or {}), {k: dict(v) for k, v in (helios or {}).items()}
        if not asked.strip():
            return {"ok": False, "error": "asked: say what the user asked for, in their words"}
        if not targets and not forms and not any(helios.values()):
            return {"ok": False, "error": "give targets or forms (or Helios settings) to change"}
        if err := self.plants.problem(library, [plant]):
            return {"ok": False, "error": err}
        if stages is not None:
            stages = sorted({int(b) for b in stages})
            if not stages:
                return {"ok": False, "error": "stages: give the BBCH stages the change is for, or leave it out to "
                                              "change the whole plant"}
            if not self.plants.stages(library):
                return {"ok": False, "error": "stages: this library was grown at one age: it has no growth stages"}
        for b in [*(stages or []), *([stage] if stage is not None else [])]:
            if err := self.plants.stage_problem(library, b):
                return {"ok": False, "error": f"stages: {err}"}
        helios_notes, helios_changes = [], {}
        if any(helios.values()):
            have = self.plants.helios_settings(library, plant)
            if have is None:
                return {"ok": False, "error": "this plant's Helios settings are not read yet: rebuild its mesh first "
                                              "(Read Helios settings)"}
            for shoot, settings in helios.items():
                for path, value in settings.items():
                    now = (have.get(shoot) or {}).get(path)
                    if now is None:
                        return {"ok": False, "error": f"helios: {shoot!r} has no setting {path!r}"}
                    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                        return {"ok": False, "error": f"helios: {shoot} {path} must be a number"}
                    helios_changes.setdefault(shoot, {})[path] = [now["value"], value]
                    helios_notes.append(f"Helios {shoot} {path}: {now['value']:g} -> {value:g}"
                                        + (f" (was {now['distribution']} {now['parameters']})"
                                           if now["distribution"] not in ("constant", "number", "int") else ""))
            helios_notes.append("Helios settings bypass the card and the build file: the plant is calibrated "
                                "without them, then built with them")
        rec, rec_sha = self.plants.records(library)[plant]
        card = self.plants.card(library)
        if not card["ok"]:
            return card
        new = json.loads(json.dumps(rec))
        new_targets, new_rows, new_forms = dict(new.get("targets") or {}), dict(new.get("card_rows") or {}), \
            dict(new.get("forms") or {})
        notes, changes = [], {"targets": {}, "forms": {}}
        slots = {a["slot"]: a for a in card["organ_forms"]}
        for slot, form in forms.items():
            a = slots.get(slot)
            if a is None:
                return {"ok": False, "error": f"forms: {slot!r} is not an organ form aspect of the card "
                                              f"({', '.join(slots) or 'the card has none'})"}
            f = next((x for x in a["forms"] if x["id"] == form), None)
            if f is None:
                return {"ok": False, "error": f"forms: {form!r} is not a form of {slot} "
                                              f"({', '.join(x['id'] for x in a['forms'])})"}
            if f["types"] and rec.get("group") not in f["types"]:
                notes.append(f"{form} occurs in {', '.join(f['types'])} on the card, and plant {plant} is "
                             f"{rec.get('group')}: built as asked")
            if not any((r.get("forms") or {}).get(slot) == form for r, _ in self.plants.records(library).values()):
                notes.append(f"no plant of this library has {form}: its build file may not make it, so the edited "
                             f"plant may look like the original")
            changes["forms"][slot] = [new_forms.get(slot), form]
            new_forms[slot] = form
            # a trait the card sizes per form: the row of the new form, and its middle unless a value is given
            for t in card["traits"]:
                if t["organ_form"] == form and t["trait"] in new_targets and t["trait"] not in targets:
                    mid = t["typical"] if t["typical"] is not None else (t["min"] + t["max"]) / 2
                    targets[t["trait"]] = mid
                    notes.append(f"{t['trait']} set to {mid:g} {t['unit'] or ''}, the middle of the card's row for "
                                 f"{form}; give a value to choose another".replace("  ", " "))
                if t["organ_form"] == form and t["trait"] in new_rows:
                    new_rows[t["trait"]] = {**new_rows[t["trait"]], "min": t["min"], "max": t["max"],
                                            "organ_form": form}
        for trait, value in targets.items():
            if trait not in new_targets:
                return {"ok": False, "error": f"targets: plant {plant} has no target for {trait!r}; its targets: "
                                              f"{', '.join(new_targets)}"}
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return {"ok": False, "error": f"targets: {trait} must be a number in the card's unit"}
            row = new_rows.get(trait) or {}
            lo, hi = row.get("min"), row.get("max")
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and not lo <= value <= hi:
                notes.append(f"{trait} {value:g} is outside the card's range {lo:g} to {hi:g}: built as asked")
            changes["targets"][trait] = [new_targets[trait], value]
            new_targets[trait] = value
        given_helios = {sh: {p: v[1] for p, v in st.items()} for sh, st in helios_changes.items()}
        if stages is None:                           # the whole plant: every stage is built from these
            new.update(targets=new_targets, card_rows=new_rows, **({"forms": new_forms} if new_forms else {}))
            if changes["targets"] or changes["forms"]:   # what the build works out from them is worked out again
                for k in (*DERIVED, "stages"):
                    new.pop(k, None)
            if given_helios:
                new.pop("stages", None)              # measured without them: not what the edited plant is
                merged = {sh: dict(v) for sh, v in (new.get("helios_overrides") or {}).items()}
                for sh, st in given_helios.items():
                    merged.setdefault(sh, {}).update(st)
                new["helios_overrides"] = merged
        else:                                        # those stages only: the plant itself stays as it was
            over = {k: dict(v) for k, v in (new.get("stage_overrides") or {}).items()}
            for b in stages:
                o = {k: (dict(v) if k != "helios" else {sh: dict(x) for sh, x in v.items()})
                     for k, v in (over.get(str(b)) or {}).items()}
                o.setdefault("targets", {}).update({t: new_targets[t] for t in changes["targets"]})
                o.setdefault("forms", {}).update({sl: new_forms[sl] for sl in changes["forms"]})
                o.setdefault("card_rows", {}).update({t: new_rows[t] for t in new_rows
                                                      if new_rows[t] != (rec.get("card_rows") or {}).get(t)})
                for sh, st in given_helios.items():
                    o.setdefault("helios", {}).setdefault(sh, {}).update(st)
                over[str(b)] = {k: v for k, v in o.items() if v}
            new["stage_overrides"] = over
            new["stages"] = {b: st for b, st in (new.get("stages") or {}).items() if int(b) not in stages}
            notes.append(f"at BBCH {', '.join(map(str, stages))} only: the other stages stay as they were, and the "
                         "plant keeps the height knob it was calibrated with, so its height there changes only as "
                         "far as the build file's response to the changed values (or Helios settings) makes it")
        notes += helios_notes
        if helios_changes:
            changes["helios"] = helios_changes
        changes["stages"] = stages or "all"
        lib = self.plants.path(library)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        eid = f"{stamp}-{hashlib.sha256(json.dumps([library, plant, changes, stage], sort_keys=True).encode()).hexdigest()[:6]}"
        d = self.dir / eid
        d.mkdir(parents=True, exist_ok=True)
        edit = {"edit": eid, "asked": asked.strip(), "library": library, "plant": plant,
                "changes": {k: v for k, v in changes.items() if v}, "notes": notes, "record": new,
                **({"helios": given_helios} if given_helios else {}),
                "stages": stages or "all", "stage": stage,
                "original_record_sha256": rec_sha,
                "library_files": {f: _sha(lib / f) for f in ("plants.jsonl", "manifest.yaml")},
                "made": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (d / "edit.json").write_text(json.dumps(edit, indent=1))
        self.session.append(eid)
        return {"ok": True, "edit": eid, "changes": edit["changes"], "notes": notes}

    # ---- reading and building

    def get(self, eid: str) -> dict | None:
        f = self.dir / eid / "edit.json"
        return json.loads(f.read_text()) if EDIT_ID.fullmatch(eid) and f.is_file() else None

    def mesh(self, eid: str) -> Path:
        return self.dir / eid / "plant.glb"

    def state(self, eid: str) -> dict:
        """ready (with what it was made from), building, failed, or missing (with why it was not started)."""
        e = self.get(eid)
        if e is None:
            return {"state": "failed", "error": f"no edit {eid!r}"}
        glb = self.mesh(eid)
        if glb.exists() and glb.with_suffix(".json").exists():
            return {"state": "ready", "meta": json.loads(glb.with_suffix(".json").read_text())}
        if eid in self.job:
            s = ht.status(self.job[eid], tail=200, jobs=self.plants.jobs)
            if s.get("state") == "running":
                return {"state": "building"}
            why = [x for x in s.get("log_tail", []) if "failed" in x] or s.get("log_tail", [])[-1:]
            return {"state": "failed", "error": why[0] if why else f"the Helios job ended ({s.get('state')})"}
        return {"state": "missing", "error": self.error.get(eid)}

    def build(self, eid: str) -> dict:
        """Start the Helios job for an edit that has no mesh yet (none while an agent run or another job runs)."""
        e = self.get(eid)
        if e is None:
            return {"ok": False, "error": f"no edit {eid!r}"}
        if self.state(eid)["state"] in ("missing", "failed"):
            lib = self.plants.path(e["library"])
            if lib is None:
                return {"ok": False, "error": f"the library of this edit is gone ({e['library']})"}
            r = {"ok": False, "error": RUNNING} if self.plants.busy() else self.plants.start(
                "mesh", [str(ht.HELIOS_PY), str(EXPORT), str(lib), str(self.dir / eid), "--edit", eid],
                str(self.dir / eid), self.plants.jobs)
            self.job.pop(eid, None)
            self.error.pop(eid, None)
            if r["ok"]:
                self.job[eid] = r["job_id"]
            else:
                self.error[eid] = r["error"]
        return {"ok": True, "state": {k: v for k, v in self.state(eid).items() if k != "meta"}}

    def discard_session(self) -> int:
        """The end of the session: this session's edits deleted (a saved one's record is in its save's version.json)."""
        import shutil
        n = 0
        for eid in self.session:
            if EDIT_ID.fullmatch(eid) and (self.dir / eid).is_dir():
                shutil.rmtree(self.dir / eid)
                n += 1
        self.session = []
        return n

    def listing(self, library: str = "") -> list[dict]:
        """The edits made so far (newest first), of one library or all."""
        out = []
        for f in sorted(self.dir.glob("*/edit.json"), reverse=True):
            e = json.loads(f.read_text())
            if not library or e["library"] == library:
                out.append({k: e.get(k) for k in ("edit", "asked", "library", "plant", "changes", "stages", "stage", "made")}
                           | {"state": self.state(e["edit"])["state"]})
        return out
