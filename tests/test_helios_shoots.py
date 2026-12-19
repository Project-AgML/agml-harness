"""helios_shoots: more side shoots than a Helios model's build wrapper allows, as child shoots (Helios's own shoot
system). Fake PlantArchitecture here; a real wheat check (asked 3, 8, 13, 16 tillers: placed all, one ear each) was
run on 18 Dec."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "library"))
import helios_shoots as hs  # noqa: E402


class AxisRotation:
    def __init__(self, pitch, yaw, roll):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


sys.modules.setdefault("pyhelios", types.ModuleType("pyhelios"))
sys.modules.setdefault("pyhelios.types", types.SimpleNamespace(AxisRotation=AxisRotation))


class PA:
    def __init__(self, refuse=()):
        self.calls, self.next, self.refuse = [], 10, set(refuse)

    def addChildShoot(self, pid, parent, node, cur, rot, r, lmax, a, b, taper, label):
        if (parent, node) in self.refuse:
            raise RuntimeError("no bud")
        self.next += 1
        self.calls.append((parent, node, label, lmax, rot))
        return self.next


def test_places_exactly_n_first_on_the_parent_then_on_those_shoots():
    pa = PA()
    ids = hs.add_side_shoots(pa, 0, 1, n=13, shoot_type="tiller", internode_length_max=0.15, seed=3)
    assert len(ids) == 13 and len(set(ids)) == 13
    first = [c for c in pa.calls if c[0] == 1]
    assert [c[1] for c in first] == [0, 1, 2, 3]                    # one per lowest node of the parent
    assert all(c[0] in ids[:4] and c[1] == 0 for c in pa.calls[4:])  # the rest on node 0 of those
    assert {c[2] for c in pa.calls} == {"tiller"} and {c[3] for c in pa.calls} == {0.15}


def test_fewer_than_the_base_nodes_and_the_same_seed_gives_the_same_plant():
    a, b = PA(), PA()
    hs.add_side_shoots(a, 0, 1, n=3, shoot_type="t", internode_length_max=0.1, seed=7)
    hs.add_side_shoots(b, 0, 1, n=3, shoot_type="t", internode_length_max=0.1, seed=7)
    assert len(a.calls) == 3 and [c[1] for c in a.calls] == [0, 1, 2]
    assert [(c[4].pitch, c[4].yaw) for c in a.calls] == [(c[4].pitch, c[4].yaw) for c in b.calls]
    assert hs.add_side_shoots(PA(), 0, 1, n=0, shoot_type="t", internode_length_max=0.1) == []


def test_a_refused_node_is_made_up_on_the_shoots_placed_and_none_placed_is_a_short_count():
    pa = PA(refuse={(1, 2)})
    ids = hs.add_side_shoots(pa, 0, 1, n=6, shoot_type="t", internode_length_max=0.1)
    assert len(ids) == 6 and [c[1] for c in pa.calls if c[0] == 1] == [0, 1, 3]
    refuse_all = PA(refuse={(1, i) for i in range(4)})
    assert hs.add_side_shoots(refuse_all, 0, 1, n=6, shoot_type="t", internode_length_max=0.1) == []


def test_quiet_buds_and_set_param_keep_each_parameters_kind():
    sp = {"vegetative_bud_break_probability_min": {"distribution": "uniform", "parameters": [0.1, 0.5]},
          "vegetative_bud_break_probability_max": 0.8, "max_nodes": 8, "flag": True,
          "phytomer_parameters": {"internode": {"max_vegetative_buds_per_petiole": 2}}}
    hs.quiet_buds(sp)
    assert sp["vegetative_bud_break_probability_min"] == {"distribution": "constant", "parameters": [0.0]}
    assert sp["vegetative_bud_break_probability_max"] == 0.0
    assert sp["phytomer_parameters"]["internode"]["max_vegetative_buds_per_petiole"] == 0
    hs.set_param(sp, "max_nodes", 6.6); hs.set_param(sp, "flag", 0)
    assert sp["max_nodes"] == 7 and sp["flag"] is False
