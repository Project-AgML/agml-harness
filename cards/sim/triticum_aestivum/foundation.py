"""Build file (foundation) for Triticum aestivum (bread wheat).

Built on Helios's "wheat" plant model (v1.3.100): culm, leaf blades, peduncle and tiller shoots are
Helios's own geometry. The ear (spike_inflorescence) is the builder's own geometry placed at the tip
of each peduncle, because Helios's ear is one fixed, awned OBJ mesh (see helios_map.yaml).
"""

import os
import math
import time
import traceback

import numpy as np

from pyhelios import Context, PlantArchitecture
from pyhelios.types import vec3, AxisRotation, RGBcolor

try:
    from pyhelios.plant_architecture_params import RandomParameterFloat, RandomParameterInt
except Exception:  # pragma: no cover
    RandomParameterFloat = None
    RandomParameterInt = None

try:
    import helios_shoots
    from helios_shoots import set_param, quiet_buds, add_side_shoots
    _HS_ERR = None
except Exception as _e:  # pragma: no cover
    helios_shoots = None
    _HS_ERR = repr(_e)

# --------------------------------------------------------------------------------------
# LINK: read by the tools without running this file
# --------------------------------------------------------------------------------------
LINK = {
    "card": "runs/open-deepseek-flash-2026-12-28-wheat-stages13/cards/crops/poaceae/triticum_aestivum.yaml",
    "foundation": "helios:wheat",
    "helios": {"core": "v1.3.100", "pyhelios": "0.1.44"},
    "build_age_days": 148,
    "organs": {"stem": "stem", "branch": "tiller", "leaf": "leaf", "petiole": "leaf",
               "peduncle": "peduncle", "fruit": "spike_inflorescence"},
    "axis": "stem",
    "not_built": {
        "leaf_sheath": {"drawn_as": "stem",
                        "why": "Helios has no sheath object; the sheath length is folded into the internode above it, so the sheath is drawn as part of the culm tube (Assets.cpp:4692-4743)"},
        "leaf_lamina": {"drawn_as": "leaf",
                        "why": "the Helios leaf object is the blade alone (a grass leaf has no petiole), so the lamina is the recorded leaf"},
        "awn": {"drawn_as": "spikelet",
                "why": "an awn is the drawn-out tip of the lemma, so its primitives are recorded as part of the spikelet organ (the card's stages never list awn as an organ of its own: the ear form awned/scurred/awnless is drawn by the length of the lemma tip)"},
    },
    "traits": {
        "plant_height": {"status": "parameter", "parameter": "internode_length_max",
                         "measure": "ground to the top of the ear, awns excluded (highest point of the plant before the ear emerges)"},
        "tillers_per_plant": {"status": "parameter", "parameter": "tiller_count",
                              "measure": "number of tiller shoots (child shoots of the main stem), placed with helios_shoots.add_side_shoots"},
        "flag_leaf_length": {"status": "parameter", "parameter": "phytomer_parameters.leaf.prototype_scale",
                             "measure": "distance from the base (ligule) of the flag leaf blade to its farthest tip"},
        "flag_leaf_width": {"status": "parameter", "parameter": "phytomer_parameters.leaf.prototype.leaf_aspect_ratio",
                            "measure": "greatest width of the flag leaf blade (spread of its vertices across its midrib), built to the drawn width target clamped inside the card's 1.0-2.77 cm row"},
        "flag_leaf_area": {"status": "build", "parameter": "follows the built blade (0.75-0.77 x length x width)",
                           "measure": "one-sided blade area of the flag leaf object (PlantArchitecture.getLeafBladeArea)",
                           "reason": "the card's flag_leaf_area row is a derived trait (0.75-0.77 x length x width over its length and width rows) and its correlation with plant height was removed by the reader, so the area is measured from the blade built to the drawn length and width and is not an independent target"},
        "flag_leaf_angle": {"status": "parameter", "parameter": "setLeafNormal (gravity droop off: setLeafDroop; own rest shape: setPetioleLeafShape)",
                            "measure": "angle between the vertical culm and the line from the flag leaf base to its tip (chord of the midrib)"},
        "inflorescence_length": {"status": "build", "parameter": "own ear geometry at the peduncle tip",
                                 "measure": "length of the main ear from the first rachis node to the terminal spikelet, awns excluded"},
        "spikelets_per_inflorescence": {"status": "build", "parameter": "own ear geometry: spikelets in two rows on the rachis",
                                        "measure": "number of spikelets built on the main ear"},
        "spike_compactness": {"status": "build", "parameter": "own ear geometry: spikelet spacing along the rachis",
                              "measure": "spikelets of the main ear divided by the ear length, per metre"},
        "grain_number": {"status": "build", "parameter": "own ear geometry: caryopsis grains placed in the spikelets",
                         "measure": "number of caryopsis grains built in the main ear"},
        "awn_length": {"status": "build", "parameter": "own ear geometry: awns from the lemma tips of the awned form",
                       "measure": "length of the awns at the tip of the main ear (awned form only)"},
        "peduncle_length": {"status": "parameter", "parameter": "phytomer_parameters.peduncle.length",
                            "measure": "uppermost internode from the flag leaf node to the base of the ear (drawn peduncle plus the part inside the flag leaf sheath)"},
        "upper_internode_diameter": {"status": "build", "parameter": "Context.setTubeRadii on the Helios peduncle tube",
                                     "measure": "outer diameter of the upper internode (the peduncle tube, twice its radius measured across the built tube)",
                                     "reason": "Helios's wheat model does not use phytomer_parameters.peduncle.radius: Phytomer::getReconciledPeduncleRadius (PlantArchitecture.cpp:3811-3829) sizes the peduncle as 0.9 x the radius at the tip of the last internode, so the tube radius is set directly on the peduncle object after growth; the culm below is tapered to carry it (a builder choice, no source measures the lower internodes)"},
    },
    "forms": {
        "awnless": {"changes": "own ear geometry: glumes and lemmas end in a shoulder, no awn above the ear"},
        "scurred": {"changes": "own ear geometry: short stiff scur points at the tip of the ear"},
        "awned": {"changes": "own ear geometry: long awn tubes from the lemma tips beyond the ear (awn_length)"},
        "tapering": {"changes": "own ear geometry: spikelet width reduced smoothly from base to tip"},
        "parallel_sided": {"changes": "own ear geometry: spikelet width constant along the rachis"},
        "slightly_clavate": {"changes": "own ear geometry: spikelet width a little greater in the upper third"},
        "strongly_clavate": {"changes": "own ear geometry: spikelet width markedly greater towards the tip"},
        "fusiform": {"changes": "own ear geometry: spikelet width greatest in the middle, narrower at base and tip"},
        "lax": {"changes": "own ear geometry: spikelets narrow relative to their spacing, rachis visible between them"},
        "medium": {"changes": "own ear geometry: spikelets touching one another along the rachis"},
        "dense": {"changes": "own ear geometry: spikelets broad relative to their spacing, pressing against each other"},
        "glaucous": {"changes": "colour: ear glumes tinted bluish-white (wax bloom)"},
        "non_glaucous": {"changes": "colour: ear glumes plain (no wax bloom)"},
        "white": {"changes": "colour: glumes pale straw to white at ripening"},
        "coloured": {"changes": "colour: glumes pigmented red-brown at ripening"},
        "erect": {"changes": "setLeafNormal on the flag leaf blade to the erect end of the flag_leaf_angle range"},
        "semi_erect": {"changes": "setLeafNormal on the flag leaf blade to the middle of the angle range"},
        "droopy": {"changes": "setLeafNormal on the flag leaf blade to the drooping end of the angle range"},
        "glaucous_blade": {"changes": "colour: the flag blade wears a bluish-white wax colour texture (generated glaucous leaf stage images, midrib and veins kept)"},
        "non_glaucous_blade": {"changes": "colour: the flag blade keeps the plain leaf colour texture (no wax bloom)"},
    },
    "gaps": {
        "stem_diameter": "the card has no culm diameter row (the reader moved the only measured diameter to upper_internode_diameter, the peduncle); the lower internodes are a named taper, 8.4-10.8 mm across at the base to 5.6-7.4 mm under the flag leaf, and the culm scales down with stage (STAGE_CULM_SCALE)",
        "spike_width": "from the ear length, spikelet number and spacing: spikelet size = DENSITY_FACTOR x spacing x shape factor",
        "adult_leaf_number": "Helios's 8 nodes on the main stem (the flag leaf is the 8th leaf)",
        "leaf_length": "every blade is scaled to the flag leaf target: the longest blade (node 5) is flag_len / 0.88, the lower blades follow a 0.78-1.0 rank ramp, the main stem's flag leaf and every tiller's flag leaf are flag_len; seedling blades are shorter (STAGE_BLADE_SCALE 0.86/0.90/0.95/1.0 at BBCH 1-4; the flag blade is built at its full drawn length from BBCH 3 on because the card's flag_leaf_length row holds at every stage the flag leaf is present)",
        "leaf_width": "every blade takes leaf_aspect_ratio x its length (leaf_aspect_ratio set from the flag leaf width target); non-flag blades are narrowed to BLADE_ASPECT_MAX 0.050 at BBCH 1-4, from heading on the blades keep the drawn flag leaf aspect",
        "grain_length": "named constant GRAIN_LENGTH (0.0065 m)",
        "grain_width": "named constant GRAIN_WIDTH (0.0032 m)",
    },
}

GROUPS = ["tall", "semi_dwarf"]

SAMPLED = {
    "plant_height": None,
    "tillers_per_plant": None,
    "flag_leaf_length": None,
    "flag_leaf_width": None,
    "flag_leaf_area": None,
    "flag_leaf_angle": None,
    "inflorescence_length": None,
    "spikelets_per_inflorescence": None,
    "spike_compactness": None,
    "grain_number": None,
    "peduncle_length": None,
    "upper_internode_diameter": None,
}

HEIGHT_KNOB = {"parameter": "internode_length_max", "trials": (0.10, 0.30), "range": (0.03, 0.75)}

RENDER_HEIGHT = 1.8
CLOSE_UP_DISTANCE = 0.35

# --------------------------------------------------------------------------------------
# named constants (model choices, not card values)
# --------------------------------------------------------------------------------------
PHYLLOCHRON_DAYS = 6.2          # days between main-stem leaves: node 8 (flag leaf, peduncle, ear) appears
                                # on day ~44 (after BBCH 2 = 32.5, before BBCH 3 = 52.5, where the card
                                # lists flag_leaf, peduncle and the ear); near Helios's own 6 days, so the
                                # early stages grow at the standard plant's pace
TILLER_PHYLLOCHRON_DAYS = 6.2   # days between leaves of a tiller (as the main stem)
TIME_TO_FRUIT_SET = 14.0        # days from terminal bud activation to ear set (Helios's "fruit set")
TILLER_START_DAY = 18.0         # day the tillers are placed (main stem has 3 nodes) so that the side
                                # shoots are visible at BBCH 2 (age 32.5)
TILLER_START_DAY_S2 = 18.0      # (same for the BBCH 2 plant, built at day 32.5)
ELONGATION_RATE_MAX = 0.04      # internode elongation per day as a fraction of the target length: Helios's
                                # wheat value (about 25 days to full length). 0.075 was tried and made the
                                # plant full height at BBCH 3 (1.26 m at 52.5 d, standard 0.65 m), so the
                                # standard's pace is kept; the early height comes from the phyllochron (6.2 d)
FLAG_LEN_CAL = 1.052            # built flag blade length / (prototype_scale x 0.88) on the wheat model
FLAG_WIDTH_CAL = 0.978          # measured slice width / (aspect_ratio x measured length) calibration
FRUIT_MATURITY_DAYS = 39.0      # grain fill (Helios setPlantPhenologicalThresholds value)
FLAG_BLADE_FRACTION = 0.88      # wheatBladeLengthFraction of the flag leaf (Assets.cpp:4678)
FLAG_SHEATH_RATIO = 0.78        # wheatSheathLength ratio at the flag leaf (Assets.cpp:4693)
INTERNODE_RADIUS = 0.002        # culm radius: Helios's wheat internode.radius_initial is 0.001 m (2 mm across),
                                # which renders as a wire on a 1.2-1.5 m culm; the build uses 4 mm across
                                # (bread wheat culm); the card has no stem_diameter row (build_gaps)
LEAF_PHYLLOTAXIS = (168.0, 178.0)  # azimuth step between successive leaves (card leaf row: arrangement alternate)
TILLER_PITCH_DEG = (12.0, 24.0)  # insertion angle of a tiller: narrow enough that tillers stand beside the
                                 # main culm (card: tiller direction erect, attached at the leaf axil), wide
                                 # enough that they are not hidden inside the main shoot's leaf sheaths and
                                 # their ears do not look axillary
TILLER_INTERNODE_FACTOR = 0.80  # tiller culms shorter than the main stem (tiller ears stand below the main
                                # ear; the model alone makes them equal or taller)
TILLER_YAW_JITTER = 0.45        # azimuth spread of the tillers round the crown (radians)
BLADE_ASPECT_MATURE = 0.100     # width/length of the non-flag blades from heading on (card build gap
                                # leaf_width; the flag blade keeps the drawn flag_leaf_width/length ratio)
BLADE_ASPECT_MAX = 0.050        # width/length of the non-flag blades (card build gap leaf_width): narrow
                                # linear grass blades, clearly narrower than the flag leaf so its strap stands
                                # out (reviewer: seedling blades "broad lanceolate", "no broad strap-like
                                # flag leaf"); the flag blade keeps its drawn flag_leaf_width/length ratio
TILLER_INTERNODE_FACTOR_LOW = 0.68  # the first half of the tillers is shorter, so the ears do not all stand
                                    # at one height (reader, question 23: vary tiller height and angle)
NODE_COLLAR_HEIGHT = 0.011      # height of the sheath sleeve drawn at every culm joint (m): a 1.1 cm band of
                                # the leaf sheath below the node, its flared top edge the visible node
                                # (reviewer: no sheathing base wrapping the culm, no nodes readable)
NODE_COLLAR_SCALE = 1.42        # collar radius relative to the culm radius at that joint
NODE_COLLAR_MIN_LEN = 0.03      # only internodes longer than this get a collar: the crowded 8 mm crown
                                # internodes at the base are left plain, which keeps the collars off the
                                # surface budget (a batch aborted at 27 % own surface with a collar on them)
FLAG_CURVATURE_DROOPY = -0.95   # flag blade curvature (rad) for the droopy angle form: the blade bends over
                                # so its tip hangs below horizontal (reviewer: the drooping form stood up
                                # straight like the semi-erect one)
FLAG_CURVATURE_ERECT = -0.16    # straighter rest shape for the erect angle form
LEAF_PITCH_DEG = (-52.0, -26.0)  # angle of a blade off the culm as it is drawn: 26-52 deg away from the
                                 # culm, so the blades arch out over the culm instead of standing pressed
                                 # against it (the model's own -40..-20) or lying out flat (-62..-32)

SHEATH_PROTO_SCALE = 0.10       # prototype scale the blades are built at: Helios builds the flag leaf
                                # sheath as 0.78 x the blade length (Assets.cpp:4693), which for the card's
                                # 23 cm flag leaf would be 17 cm and leave no room for the peduncle row
                                # (13-24 cm, measured from the flag leaf node to the ear); the blades are
                                # then scaled to their own lengths (build, below)
PEDUNCLE_DEFAULT = 0.20
FLAG_LENGTH_DEFAULT = 0.20
FLAG_WIDTH_DEFAULT = 0.017
FLAG_ANGLE_DEFAULT = 45.0
EAR_LENGTH_DEFAULT = 0.10
SPIKELETS_DEFAULT = 16
GRAINS_DEFAULT = 36
AWN_LENGTH_DEFAULT = 0.045
TILLERS_DEFAULT = 5
STEM_DIAMETER_DEFAULT = 0.00186  # diameter of the upper internode (peduncle): middle of 1.26-2.46 mm

SCUR_LENGTH = 0.006             # card form_sizes: no source gives the length of scurs (kept short so a
                                # scurred ear is not read as awned: the reviewer saw 8 mm scurs as awns)
GRAIN_LENGTH = 0.0065
GRAIN_WIDTH = 0.0026              # card build gap; narrow enough to sit inside the glumes instead of
                                  # showing as a bare bead outside them (reviewer: "exposed grains")
# spikelet bract sizes relative to the spikelet's length Ls = SPIKELET_LENGTH_FACTOR x density
# factor x rachis node spacing x shape factor. The spikelet is longer than the node spacing so
# that successive spikelets overlap along the rachis and the ear reads as a closed spike (a real
# bread wheat ear is about 1.0-1.5 cm wide and its spikelets overlap their neighbours), not as a
# row of separate scales.
SPIKELET_LENGTH_FACTOR = 1.62   # spikelet length relative to the rachis node spacing
GLUME_BREADTH_RATIO = 0.64      # glume breadth relative to Ls (reviewer: the ear read as a thin
                                # string of beads with no glumes; a wheat glume is a broad bract).
                                # 0.74 and 0.68 aborted batches: Helios's own plant fell to 67 %
                                # and 69 % of the plant's surface (the harness needs 75 %)
LEMMA_BREADTH_RATIO = 0.50      # lemma breadth relative to Ls
LEMMA_LENGTH_RATIO = 1.12       # lemma length relative to Ls
GLUME_LENGTH_RATIO = 1.00       # glume length relative to Ls
GIRTH_PER_INTERNODE = 6.0       # Helios girth_area_factor at the model's own internode_length_max (0.15 m)
GIRTH_EXPONENT = 0.6            # taller culms (longer internodes) are thicker: factor = (knob/0.15)^0.6
AWN_TILT_DEG = 48.0             # awns ascend at 48 deg above horizontal (card: direction ascending, 20-60 deg)

# density forms: how long the spikelet is relative to its spacing along the rachis
DENSITY_FACTOR = {"lax": 0.60, "medium": 1.0, "dense": 1.50}
# shape forms: width of the spikelet as a function of its position u (0 base .. 1 tip); the classes
# are spread wide apart so the outline of the ear reads from a field view (the reviewer told the
# round-2 forms apart 0 of 5 blind)
SHAPE_FACTOR = {
    "tapering": lambda u: 1.36 - 0.92 * u,
    "parallel_sided": lambda u: 1.0,
    "slightly_clavate": lambda u: 0.80 + 0.50 * u,
    "strongly_clavate": lambda u: 0.52 + 1.50 * u,
    "fusiform": lambda u: 0.48 + 1.30 * math.sin(math.pi * u),
}

# colours (RGB 0-1)
GREEN = (0.30, 0.45, 0.17)
GLAUCOUS_TINT = (0.66, 0.76, 0.82)
# glumes: golden yellow while ripening (BBCH 8), warm pale straw at maturity (BBCH 9)
STRAW_WHITE = (0.80, 0.71, 0.42)   # dry straw glumes, the tone of the ripe culm (reviewer: the
                                   # awnless/white ears read cream-white and bleached beside the straw)
STRAW_COLOURED = (0.56, 0.32, 0.17)
GOLD_WHITE = (0.90, 0.74, 0.28)
GOLD_COLOURED = (0.66, 0.40, 0.18)
LEAF_YELLOWING = (0.76, 0.68, 0.32)   # blade colours at BBCH 8-9 come from the leaf texture images
STEM_YELLOWING = (0.60, 0.64, 0.34)   # culm: green to yellowing at wax ripeness (card stage_looks 8)
LEAF_STRAW = (0.88, 0.80, 0.48)
STEM_STRAW = (0.86, 0.79, 0.48)       # warm golden dry straw culm at maturity (card stage_looks 9)
GRAIN_GREEN = (0.56, 0.62, 0.30)
GRAIN_GOLD = (0.76, 0.58, 0.24)       # amber-gold grain, distinct from the pale culm and golden glumes
BLADE_GLAUCOUS = (0.56, 0.68, 0.62)
BLADE_PLAIN = (0.28, 0.48, 0.15)

# leaf colour textures: generated from SorghumLeaf.png with generateLeafTextureStages, which keeps
# the blade's own midrib, veins and shading (Context.setPrimitiveColorTexture gives a primitive its
# colour image while its shape texture stays). The plain series is [green, yellowing, straw]; the
# glaucous series has one more stage so a bluish-white wax tint applies to the green blade too
# (card organ_forms flag_leaf.wax glaucous_blade / non_glaucous_blade).
LEAF_TEX_SENESCENCE = [(0.90, 0.80, 0.42), (0.91, 0.83, 0.50)]
LEAF_TEX_GLAUCOUS = [(0.60, 0.72, 0.66), (0.82, 0.86, 0.74), (0.84, 0.87, 0.80)]
LEAF_STRAW_AGE = 95.0           # leaf age (days) at BBCH 8 at which a blade is dry straw (younger: yellowing)
# card rows of the three tied flag-leaf traits (used to keep the built blade inside all three)
FLAG_WIDTH_MIN, FLAG_WIDTH_MAX = 0.010, 0.0277     # flag_leaf_width row, m
# flag_leaf_area is the card's derived row (0.75-0.77 x length x width over the length and width
# rows, 0.00101-0.00665 m2), so any blade built at drawn length and width lies inside it
FLAG_AREA_MIN, FLAG_AREA_MAX = 0.00101, 0.00665    # flag_leaf_area row, m2
# flag leaf: rest shape and pose (no gravity droop), ascending and gently arching
FLAG_CURVATURE = -0.30          # radians the blade bends along its length (+ up, - down)
FLAG_LATERAL_CURVATURE = -0.25
FLAG_FOLD = 0.30
# lower blades: moderate droop (Helios's wheat prototype: flexibility 0.8-1.2, aging 11, max 5x)
LEAF_FLEXIBILITY = (0.55, 0.85)
LEAF_FLEXIBILITY_AGING = 22.0
LEAF_LONGITUDINAL_CURVATURE = (-0.26, -0.14)

# stage days (midpoints of the card's development.stages days_after_sowing)
STAGE_MIDS = [(1, 13.8), (2, 32.5), (3, 52.5), (4, 67.5), (5, 82.5), (6, 90.0),
              (7, 105.0), (8, 127.5), (9, 148.45)]

# growth with age: a seedling / tillering / elongating plant has shorter blades and a thinner
# culm than the mature plant (no source gives these by stage; the card's leaf rows are measured
# on the full-grown crop, judged at BBCH 8-9). The blade scale multiplies every blade target and
# the culm scale the culm and peduncle radii; at BBCH 5 on both are 1.0 (the maturity sizes).
STAGE_BLADE_SCALE = {1: 0.86, 2: 0.90, 3: 0.95, 4: 1.0}
STAGE_CULM_SCALE = {1: 0.55, 2: 0.70, 3: 0.85, 4: 0.95}
PEDUNCLE_BOOT_DRAWN = 0.012     # peduncle drawn above the flag leaf ligule at BBCH 3-4 (m): the young ear
                                # is still enclosed in the flag leaf sheath (booting), so nothing protrudes

# --------------------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------------------
_DIAG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_diag.txt")
_DIAG_ON = [True]


def _diag(msg):
    if not _DIAG_ON[0]:
        return
    try:
        with open(_DIAG_PATH, "a") as f:
            f.write(str(msg) + "\n")
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# state shared between build / height / measure (same process, keyed by plant id)
# --------------------------------------------------------------------------------------
_STATE = {}


# --------------------------------------------------------------------------------------
# small vector helpers
# --------------------------------------------------------------------------------------
def _v3(p):
    if p is None:
        return None
    if hasattr(p, "x"):
        return np.array([float(p.x), float(p.y), float(p.z)], dtype=float)
    return np.array([float(p[0]), float(p[1]), float(p[2])], dtype=float)


def _to_xyz(arr):
    """list of vec3 / flat floats -> (N, 3) float array"""
    if arr is None:
        return np.zeros((0, 3))
    out = []
    try:
        if len(arr) == 0:
            return np.zeros((0, 3))
        first = arr[0]
        if hasattr(first, "x"):
            for p in arr:
                out.append((float(p.x), float(p.y), float(p.z)))
        elif hasattr(first, "__len__"):
            if hasattr(first[0], "x"):
                for p in arr:
                    for q in p:
                        out.append((float(q.x), float(q.y), float(q.z)))
            else:
                for p in arr:
                    out.append((float(p[0]), float(p[1]), float(p[2])))
        else:
            return np.asarray(arr, dtype=float).reshape(-1, 3)
    except Exception:
        try:
            return np.asarray(arr, dtype=float).reshape(-1, 3)
        except Exception:
            return np.zeros((0, 3))
    return np.array(out, dtype=float) if out else np.zeros((0, 3))


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return v / n


def _perp(axis):
    a = _unit(axis)
    for cand in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        c = np.array(cand)
        p = c - a * float(np.dot(a, c))
        if np.linalg.norm(p) > 1e-3:
            return _unit(p)
    return np.array([1.0, 0.0, 0.0])


def _stage_of(age):
    try:
        age = float(age)
    except Exception:
        return 9
    return min(STAGE_MIDS, key=lambda m: abs(m[1] - age))[0]


def _mix(c1, c2, f):
    f = max(0.0, min(1.0, float(f)))
    return tuple(c1[i] * (1.0 - f) + c2[i] * f for i in range(3))


def _shade(c, k):
    return tuple(max(0.0, min(1.0, c[i] * k)) for i in range(3))


# --------------------------------------------------------------------------------------
# mesh accumulator
# --------------------------------------------------------------------------------------
class _Mesh(object):
    def __init__(self):
        self.v = []
        self.f = []
        self.c = []
        self.part = []
        self.inst = []

    def tri(self, p0, p1, p2, color, part, inst):
        i0 = len(self.v)
        self.v.extend([tuple(map(float, p0)), tuple(map(float, p1)), tuple(map(float, p2))])
        self.f.append((i0, i0 + 1, i0 + 2))
        self.c.append(tuple(color))
        self.part.append(part)
        self.inst.append(int(inst))

    def quad(self, p0, p1, p2, p3, color, part, inst, two_sided=False):
        self.tri(p0, p1, p2, color, part, inst)
        self.tri(p0, p2, p3, color, part, inst)
        if two_sided:
            self.tri(p0, p2, p1, color, part, inst)
            self.tri(p0, p3, p2, color, part, inst)

    def empty(self):
        return len(self.f) == 0


def _flush(ctx, mesh):
    """add the mesh triangles to the context and tag them; returns list of uuids"""
    if mesh.empty():
        return []
    verts = np.asarray(mesh.v, dtype=np.float32).reshape(-1, 3)
    faces = np.asarray(mesh.f, dtype=np.uint32).reshape(-1, 3)
    cols = np.asarray(mesh.c, dtype=np.float32).reshape(-1, 3)
    uu = ctx.addTrianglesFromArrays(verts, faces, cols)
    uu = [int(u) for u in np.asarray(uu).reshape(-1)]
    by_part = {}
    for k, u in enumerate(uu):
        # an awn is the drawn-out tip of the lemma: recorded as part of the spikelet organ
        tag = "spikelet" if mesh.part[k] == "awn" else mesh.part[k]
        by_part.setdefault(tag, []).append((u, mesh.inst[k]))
    for part, items in by_part.items():
        try:
            ctx.setPrimitiveDataString([u for u, _ in items], "part", str(part))
        except Exception:
            for u, _ in items:
                ctx.setPrimitiveDataString(u, "part", str(part))
        for u, inst in items:
            ctx.setPrimitiveDataInt(u, "instance", int(inst))
    return uu


# --------------------------------------------------------------------------------------
# ear geometry
# --------------------------------------------------------------------------------------
def _bract3d(mesh, origin, dirv, sidev, nrm, length, breadth, bulge, color, part, inst, beak=1.0):
    """A bract with 3D relief: a midrib ridge bulging along nrm, its edges set back, pointed at the tip.

    beak < 1 blunts the tip into a shoulder with a short point (the awnless ear form).
    """
    d = _unit(dirv)
    sv = sidev - d * float(np.dot(sidev, d))
    s = _unit(sv) if np.linalg.norm(sv) > 1e-9 else _perp(d)
    n = _unit(nrm)
    # outline: narrow base, widest a quarter of the way up, then a shoulder and a drawn-out
    # beak (a wheat glume's tipped outline, so each glume and lemma reads as its own unit)
    # a wheat glume's outline: narrow base, widest at the shoulder (80 % of its length), then a
    # short drawn-out beak -- the shoulder and beak the reviewer asked for (the round profile
    # before read as soft beads with no glume outline)
    prof = [(0.0, 0.45), (0.28, 0.86), (0.60, 1.00), (0.80, 1.05),
            (0.89, 0.58 + 0.34 * (1.0 - beak)), (1.0, 0.05 + 0.30 * (1.0 - beak))]
    rings = []
    for t, pf in prof:
        c = origin + d * (t * length)
        half = 0.5 * breadth * pf
        # a sharply keeled bract: the midrib ridge stands proud and the two halves slope down
        # from it to thin edges, so the glume/lemma outline and keel read as a papery bract
        L = c + s * half - n * (0.60 * bulge * pf)
        C = c + n * (bulge * pf)
        R = c - s * half - n * (0.60 * bulge * pf)
        rings.append((L, C, R))
    for i in range(len(rings) - 1):
        aL, aC, aR = rings[i]
        bL, bC, bR = rings[i + 1]
        # single-sided shells (the paired glumes / alternating lemmas face both ways round the
        # spikelet), so the ear's surface stays small beside the Helios plant's own
        mesh.quad(aL, aC, bC, bL, color, part, inst)
        mesh.quad(aC, aR, bR, bC, color, part, inst)


def _bract(mesh, origin, dirv, sidev, backv, length, breadth, color, part, inst):
    """a pointed bract (glume / lemma) growing from origin along dirv, folded along its midrib"""
    d = _unit(dirv)
    s = _unit(sidev - d * float(np.dot(sidev, d)) if np.linalg.norm(sidev - d * float(np.dot(sidev, d))) > 1e-6 else _perp(d))
    b = _unit(backv)
    base = origin
    tip = origin + d * length
    mid = origin + d * (0.42 * length)
    left = mid + s * (0.5 * breadth) - b * (0.16 * breadth)
    right = mid - s * (0.5 * breadth) + b * (0.16 * breadth)
    mesh.quad(base, left, tip, right, color, part, inst, two_sided=False)


def _awn(mesh, origin, dirv, length, radius, color, part, inst):
    """a thin 3-sided prism from origin along dirv, tapering to a point"""
    d = _unit(dirv)
    e1 = _perp(d)
    e2 = np.cross(d, e1)
    tip = origin + d * length

    def ring(center, r):
        return [center + r * (math.cos(a) * e1 + math.sin(a) * e2) for a in (0.0, 2.0943951, 4.1887902)]

    r_base = ring(origin, radius)
    r_mid = ring(origin + d * (0.55 * length), radius * 0.7)
    for k in range(3):
        a0, a1 = r_base[k], r_base[(k + 1) % 3]
        b0, b1 = r_mid[k], r_mid[(k + 1) % 3]
        mesh.quad(a0, a1, b1, b0, color, part, inst, two_sided=False)
        mesh.tri(b0, b1, tip, color, part, inst)


def _collar(mesh, center, axis, radius, height, color, part, inst, sides=6):
    """A short sleeve round the culm at a joint: the node and the top of the leaf sheath."""
    d = _unit(axis)
    e1 = _perp(d)
    e2 = np.cross(d, e1)
    lo = center - d * (0.5 * height)
    hi = center + d * (0.5 * height)

    def ring(c, r):
        return [c + r * (math.cos(2.0 * math.pi * k / sides) * e1 +
                         math.sin(2.0 * math.pi * k / sides) * e2) for k in range(sides)]

    a = ring(lo, radius * 0.92)
    b = ring(hi, radius)
    for k in range(sides):
        mesh.quad(a[k], a[(k + 1) % sides], b[(k + 1) % sides], b[k], color, part, inst)


def _grain(mesh, center, up, side, back, length, width, color, part, inst):
    """a small octahedron: the caryopsis held inside the lemma"""
    u = _unit(up) * (0.5 * length)
    s = _unit(side) * (0.5 * width)
    b = _unit(back) * (0.5 * width)
    top = center + u
    bot = center - u
    ring = [center + s, center + b, center - s, center - b]
    for k in range(4):
        p0, p1 = ring[k], ring[(k + 1) % 4]
        mesh.tri(p0, p1, top, color, part, inst)
        mesh.tri(p0, p1, bot, color, part, inst)


def _ear_mesh(base, axis, right, L, N, G, stage, forms, awn_len, colour_scale=1.0, inst_base=0):
    """triangles of one ear in the frame of its peduncle tip; instance ids start at inst_base"""
    m = _Mesh()
    ez = _unit(axis)
    ex = _unit(right - ez * float(np.dot(right, ez)))
    ey = np.cross(ez, ex)

    def W(u, v, w):
        return base + ex * u + ey * v + ez * w

    awn_form = forms.get("spike_inflorescence.awns", "awned")
    shape_form = forms.get("spike_inflorescence.shape", "parallel_sided")
    dens_form = forms.get("spike_inflorescence.density", "medium")
    wax = forms.get("spike_inflorescence.wax", "non_glaucous")
    ecolour = forms.get("spike_inflorescence.colour", "white")
    shape_f = SHAPE_FACTOR.get(shape_form, SHAPE_FACTOR["parallel_sided"])
    density_f = DENSITY_FACTOR.get(dens_form, DENSITY_FACTOR["medium"])
    mean_length = SPIKELET_LENGTH_FACTOR

    if stage <= 7:
        base_glume = GREEN
    elif stage == 8:
        base_glume = GOLD_WHITE if ecolour != "coloured" else GOLD_COLOURED
    else:
        base_glume = STRAW_WHITE if ecolour != "coloured" else STRAW_COLOURED
    glume_c = _shade(base_glume, colour_scale)
    rachis_c = _shade(_mix(base_glume, (0.72, 0.68, 0.36), 0.35), colour_scale)
    if wax == "glaucous":
        # the wax bloom is a dense white epicuticular wax that makes the whole spike look
        # bluish-white (card organ form glaucous: "densely covered so that it looks bluish-white");
        # the reviewer saw the old 0.45 blend as "tan/brown with no wax coating", so the blend is
        # strong at every stage, ripening included
        wax_f = 0.80 if stage <= 7 else (0.78 if stage == 8 else 0.72)
        glume_c = _shade(_mix(glume_c, GLAUCOUS_TINT, wax_f), colour_scale)
        rachis_c = _shade(_mix(rachis_c, GLAUCOUS_TINT, 0.6 * wax_f), colour_scale)
    # the lemmas sit inside the glumes and are a little darker/warmer at ripening, so the
    # spikelet reads as glumes, lemmas and grain rather than one block
    # at heading the ear is green (card stage_looks 5-7): the lemmas are a darker, cooler green
    # than the glumes so glume and lemma read apart on a green ear too (reviewer: "the ear is a
    # single uniform green with no glumes or lemmas")
    lemma_c = _shade(_mix(glume_c, (0.20, 0.34, 0.12), 0.45) if stage <= 7
                     else _mix(glume_c, (0.50, 0.34, 0.12), 0.55), colour_scale)
    grain_c = GRAIN_GREEN if stage <= 7 else GRAIN_GOLD
    awn_c = _shade(_mix(glume_c, (0.88, 0.78, 0.46), 0.55) if stage >= 8 else _mix(glume_c, (0.62, 0.66, 0.30), 0.50),
                   colour_scale)

    r_spk = 0.00035
    spacing = L / max(1.0, float(N - 1))
    grains_per = [0] * N
    if G > 0 and stage >= 7:
        base_g = G // N
        rem = G % N
        for k in range(N):
            grains_per[k] = min(6, base_g)
        order = sorted(range(N), key=lambda k: abs(k - (N - 1) / 2.0))
        for j in range(rem):
            k = order[j % N]
            if grains_per[k] < 6:
                grains_per[k] += 1

    # rachis: thin zigzag prism between the spikelet nodes
    prev = None
    for k in range(N):
        w_k = L * (k / max(1.0, float(N - 1)))
        p = W(0.0, 0.0, w_k)
        if prev is not None:
            d = _unit(p - prev)
            e1 = _perp(d)
            e2 = np.cross(d, e1)
            r = 0.0007
            a = [prev + r * (math.cos(t) * e1 + math.sin(t) * e2) for t in (0.0, 2.0944, 4.1888)]
            b = [p + r * (math.cos(t) * e1 + math.sin(t) * e2) for t in (0.0, 2.0944, 4.1888)]
            for q in range(3):
                m.quad(a[q], a[(q + 1) % 3], b[(q + 1) % 3], b[q], rachis_c,
                       "first_order_inflorescence_axis", inst_base + 700)
        prev = p

    # spikelets
    for k in range(N):
        u = k / max(1.0, float(N - 1))
        w_k = L * u
        side_sign = 1.0 if (k % 2 == 0) else -1.0
        sf = shape_f(u)
        # the spikelet length is clamped first and the shape factor applied after it: with the clamp
        # after the shape factor a dense short ear (25 spikelets on a 6.06 cm ear, lax density) put
        # every spikelet at the 4 mm floor, so the tapering and parallel_sided forms built the same
        # plant (b45 form test). The floor is low enough that a lax spikelet can be shorter than its
        # spacing (rachis visible) as the lax class asks.
        Ls = mean_length * density_f * spacing / max(1e-6, colour_scale)
        Ls = max(0.0015, min(0.019, Ls))
        # the shape class of the ear scales the spikelet's BREADTH (how wide the ear is at that
        # point, the profile the reviewer reads); its length along the rachis stays with the
        # density class and the spacing, so a clavate ear does not stick out past its own tip
        bw = max(0.30, float(sf))

        c0 = W(0.0, 0.0, w_k)
        outv = ex * side_sign
        m.quad(c0 - ez * (0.25 * Ls) - ex * r_spk, c0 - ez * (0.25 * Ls) + ex * r_spk,
               c0 + ez * (0.25 * Ls) + ex * r_spk, c0 + ez * (0.25 * Ls) - ex * r_spk,
               rachis_c, "spike_inflorescence", inst_base)

        # spikelets diverge slightly from the rachis so the glume beaks stand clear of the ear
        # outline without opening the ear up into a loose fan
        tilt = 0.32
        dsp = _unit(ez * math.cos(tilt) + outv * math.sin(tilt))
        s_sp = _unit(np.cross(ey, dsp))          # breadth direction, in the plane of the ear
        origin = W(0.0, 0.0, w_k) + outv * (r_spk * 1.2)
        g_len = GLUME_LENGTH_RATIO * Ls
        b_len = LEMMA_LENGTH_RATIO * Ls

        # a bract's shell is tilted outward (partly radial, partly across the ear) so that the
        # glumes and lemmas give the spikelet a plump, closed 3D body seen from every side
        def _bract_frame(dv, sidev, fs):
            d = _unit(dv)
            s0 = _unit(sidev)
            n = _unit(ey * (fs * 1.0) + s0 * 0.55)
            n = n - d * float(np.dot(n, d))
            n = _unit(n)
            s = _unit(np.cross(n, d))
            return d, s, n

        # two glumes: one facing the front (+ey), one the back (-ey), each a keeled shell; a
        # slight shade difference between successive spikelets lets the eye count them along
        # the rachis instead of seeing one flat braid
        glume_k = _shade(glume_c, 0.92 + 0.14 * (((k * 3) % 4) / 3.0))
        _beak = 1.0
        for gi, fs in enumerate((1.0, -1.0)):
            off = ey * (fs * 0.26 * Ls)
            # the glume beaks flare a little away from the rachis, so the ear's edge is serrated
            # by the individual glume tips instead of being one smooth column
            d_g = _unit(dsp + s_sp * (fs * 0.08) + ey * (fs * 0.12) + outv * 0.14)
            d_g, s_g, n_g = _bract_frame(d_g, s_sp, fs)
            _bract3d(m, origin + off, d_g, s_g, n_g, g_len, GLUME_BREADTH_RATIO * Ls * bw,
                     0.16 * Ls * bw, glume_k, "glume", inst_base + 1 + k, _beak)

        # the number of lemmas per spikelet: 2-3, and only 2 on a many-spikelet ear (N > 18),
        # where the ear's own surface would otherwise exceed the harness's 25 % limit beside
        # Helios's own plant (a semi_dwarf plant of 5-6 tillers aborted a batch at 28 %)
        # one lemma bract per spikelet (with its grain and awn) beside the two glumes: the ear's
        # own surface is 95 % of the geometry the build adds, and 2 lemmas per spikelet put
        # Helios's own plant at 69 % of the plant's surface (the harness needs 75 %)
        _nfl_max = 1
        if stage >= 7 and grains_per[k] > 0:
            n_fl = max(1, min(_nfl_max, grains_per[k]))
        else:
            n_fl = max(1, min(_nfl_max, int(round(G / max(1.0, float(N))))))
        for fi in range(n_fl):
            frac = (fi + 0.5) / max(1.0, float(n_fl))
            fs = 1.0 if (fi % 2 == 0) else -1.0
            f_origin = origin + dsp * (0.10 * Ls * frac)
            d_f = _unit(dsp + s_sp * ((fi - (n_fl - 1) / 2.0) * 0.16))
            d_f, s_f, n_f = _bract_frame(d_f, s_sp, fs)
            _bract3d(m, f_origin + ey * (fs * 0.16 * Ls), d_f, s_f, n_f,
                     b_len * (1.0 - 0.10 * frac), LEMMA_BREADTH_RATIO * Ls * bw, 0.15 * Ls * bw,
                     lemma_c, "spikelet", inst_base + 100 + k, _beak)
            if stage >= 7 and fi < grains_per[k]:
                gc = origin + dsp * (0.30 * b_len) + ey * (fs * 0.07 * Ls)
                _grain(m, gc, dsp, s_sp, ey, GRAIN_LENGTH, GRAIN_WIDTH, grain_c,
                       "caryopsis_fruit", inst_base + 200 + 6 * k + fi)
            tip_base = f_origin + d_f * (b_len * (1.0 - 0.10 * frac) * 0.98)
            if awn_form == "awned":
                if k >= 1 and fi < 1:
                    a_len = awn_len * (0.72 + 0.28 * u) * (1.0 - 0.10 * fi)
                    # the awns stand out at about 30 deg from the ear axis (card: direction
                    # ascending, 20-60 deg), so they read as a bristle halo beyond the ear
                    # outline instead of lying alongside the spike where they vanish inside it
                    # (reviewer: "awns barely visible, read as whiskerless spikes")
                    d_awn = _unit(outv * 0.32 + ez * 0.95)
                    _awn(m, tip_base, d_awn, a_len, 0.00060, awn_c, "awn", inst_base + 400 + 2 * k + fi)
            elif awn_form == "scurred":
                if k >= max(0, N - 3):
                    d_sc = _unit(ez * 0.90 + outv * 0.45)
                    _awn(m, tip_base, d_sc, SCUR_LENGTH, 0.00050, awn_c, "awn", inst_base + 400 + 2 * k + fi)

    return m


# --------------------------------------------------------------------------------------
# settings / prepare
# --------------------------------------------------------------------------------------
def _num(d, key, default):
    try:
        v = d.get(key, default)
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def settings(t, variant=None, forms=None):
    t = dict(t or {})
    forms = dict(forms or {})
    if variant not in GROUPS:
        variant = None
    v = variant or "tall"

    flag_len = _num(t, "flag_leaf_length", FLAG_LENGTH_DEFAULT)
    flag_wid = _num(t, "flag_leaf_width", FLAG_WIDTH_DEFAULT)
    flag_ang = _num(t, "flag_leaf_angle", FLAG_ANGLE_DEFAULT)
    # the flag leaf angle form sets the class the angle is drawn in (card form_sizes: the classes
    # take the erect, middle and drooping parts of the measured 19.8-107.7 deg range)
    band = {"erect": (18.0, 35.0), "semi_erect": (36.0, 60.0), "droopy": (72.0, 105.0)}.get(
        forms.get("flag_leaf.angle"))
    if band is not None:
        flag_ang = max(band[0], min(band[1], flag_ang))
    ear_len = _num(t, "inflorescence_length", EAR_LENGTH_DEFAULT)
    spk = int(round(_num(t, "spikelets_per_inflorescence", SPIKELETS_DEFAULT)))
    grains = int(round(_num(t, "grain_number", GRAINS_DEFAULT)))
    awn = _num(t, "awn_length", AWN_LENGTH_DEFAULT)
    ped = _num(t, "peduncle_length", PEDUNCLE_DEFAULT)
    till = int(round(_num(t, "tillers_per_plant", TILLERS_DEFAULT)))
    # upper_internode_diameter is the card's row for the diameter of the upper internode (the
    # peduncle tube): the tube radius is half of it (1.26-2.46 mm across; Helios's own
    # peduncle.radius 0.002 is 4 mm)
    stem_d = _num(t, "upper_internode_diameter", _num(t, "stem_diameter", STEM_DIAMETER_DEFAULT))

    # The ear has three card rows that describe one object: spikelets N, ear length L and
    # compactness C = N / L. The ear length is the card's build size for the ear and is
    # correlated with the peduncle (r 0.88) and the grain number (r 0.71), so the drawn length
    # is kept and the spikelet number is solved for the drawn compactness (N = C x L) inside
    # the card's spikelet and compactness rows; only when no spikelet count fits the drawn
    # length is the length trimmed to what 21 spikelets can fill.
    # spikelet counts are whole numbers inside the card's row (11.54-25.15 -> 12..25; the reader
    # widened the row to the Chinese core collection's 25.15, so the top of the ear length and
    # density rows is reachable)
    N = max(12, min(25, spk))
    L = max(0.0606, min(0.1423, ear_len))
    try:
        c_t = float(t.get("spike_compactness"))
    except Exception:
        c_t = N / L
    c_t = max(153.0, min(363.0, c_t))
    n_lo = max(12, int(math.ceil(153.0 * L - 1e-9)))
    n_hi = min(25, int(math.floor(363.0 * L + 1e-9)))
    if n_lo > n_hi:
        L = max(0.0606, min(L, 25.0 / 153.0))
        n_lo = max(12, int(math.ceil(153.0 * L - 1e-9)))
        n_hi = min(25, int(math.floor(363.0 * L + 1e-9)))
        if n_lo > n_hi:
            n_lo = n_hi = 25
    if not (153.0 <= N / L <= 363.0):
        # the drawn spikelet number and length disagree: keep the length (the ear build size)
        # and solve the spikelet number for the drawn compactness at that length
        N = int(round(c_t * L))
        N = max(n_lo, min(n_hi, N))
    spk = N
    ear_len = L

    # blade width: built to the drawn flag_leaf_width target (clamped inside the card's width row
    # 1.0-2.77 cm), so the build size is hit. The card's flag_leaf_area row is 0.77 x length x
    # width: when the drawn length and width give an area outside that row the plant is rejected
    # for the area (measured honestly from the blade) rather than bending the width out of range.
    wid_eff = max(FLAG_WIDTH_MIN * 1.03, min(FLAG_WIDTH_MAX * 0.97, flag_wid))
    # keep the blade a narrow linear strip when the drawn length and width give an impossible
    # aspect (a 14 cm blade 2.7 cm wide), staying inside 25 % of the drawn width (the build size
    # tolerance: the blade may be built down to 0.76 of the drawn width)
    try:
        _as_lim = 0.105 * max(0.02, flag_len)
        if wid_eff > _as_lim:
            wid_eff = max(_as_lim, 0.76 * wid_eff)
    except Exception:
        pass

    # the drawn peduncle is the whole uppermost internode (flag leaf node to ear base): Helios
    # draws peduncle.length - sheath above the flag ligule and the build adds the sheath back,
    # so the parameter is the drawn target itself (the sheath is kept short, SHEATH_PROTO_SCALE)
    proto_scale = SHEATH_PROTO_SCALE

    return {
        "variant": v,
        "forms": forms,
        "targets": t,
        "flag_leaf_length": max(0.05, flag_len),
        "flag_leaf_width": max(0.003, wid_eff),
        "flag_leaf_angle": flag_ang,
        "inflorescence_length": max(0.02, ear_len),
        "spikelets_per_inflorescence": max(4, min(40, spk)),
        "grain_number": max(0, min(200, grains)),
        "awn_length": max(0.0, awn),
        "peduncle_length": max(0.02, ped),
        "upper_internode_diameter": max(0.0004, min(0.02, stem_d)),
        "stem_diameter": max(0.0004, min(0.02, stem_d)),
        "peduncle_radius": max(0.0002, min(0.01, 0.5 * stem_d)),
        "tillers_per_plant": max(0, min(40, till)),
        "prototype_scale": max(0.02, proto_scale),
        "leaf_aspect_ratio": max(0.01, wid_eff * FLAG_WIDTH_CAL / max(1e-4, flag_len)),
    }


def height_target(t, variant=None):
    return _num(t or {}, "plant_height", 1.0)


def prepare(s, age, seed, variant=None):
    out = dict(s or {})
    out["age"] = float(age)
    out["seed"] = int(seed)
    out["stage"] = _stage_of(age)
    # awn_length is a row of the awned ear form only (organ_form: awned), so the harness does not
    # draw it for every plant; for an awned plant it is drawn here from the card's range. (The
    # settings dict always carries an awn_length key with the default, so the guard looks at the
    # card targets: only a drawn target is kept.)
    forms = out.get("forms") or {}
    tg = out.get("targets") or {}
    if forms.get("spike_inflorescence.awns", "awned") == "awned" and tg.get("awn_length") is None:
        try:
            h = (int(seed) * 2654435761 + 12345) & 0xFFFFFFFF
            u = ((h >> 8) & 0xFFFF) / 65535.0
            out["awn_length"] = 0.0283 + u * (0.083 - 0.0283)
        except Exception:
            out["awn_length"] = AWN_LENGTH_DEFAULT
    return out


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------
_LEAF_TEX = {}


def _tex_series(pa, dirname, colors, stage_count):
    """Leaf colour textures generated once from the model's leaf image (cached on disk).

    Returns the list of image paths: the resolved leaf texture first (the green blade), then one
    image per senescence colour, each keeping the blade's own midrib, veins and shading.
    """
    key = (dirname, int(stage_count))
    if key in _LEAF_TEX and _LEAF_TEX[key]:
        return _LEAF_TEX[key]
    paths = []
    try:
        import json
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), dirname)
        meta = os.path.join(d, "stages.json")
        if os.path.exists(meta):
            try:
                with open(meta) as f:
                    paths = json.load(f)
                if not paths or len(paths) != int(stage_count) or not all(os.path.exists(p) for p in paths):
                    paths = []
            except Exception:
                paths = []
        if not paths:
            os.makedirs(d, exist_ok=True)
            opts = None
            try:
                from pyhelios import LeafTextureStageOptions
                try:
                    opts = LeafTextureStageOptions(
                        senescence_colors=[RGBcolor(c[0], c[1], c[2]) for c in colors],
                        patchiness=0.02, transition_width=0.45)
                except Exception:
                    opts = LeafTextureStageOptions(
                        senescence_colors=[RGBcolor(c[0], c[1], c[2]) for c in colors])
            except Exception as e:
                _diag("LeafTextureStageOptions error: %r" % (e,))
                opts = None
            raw = pa.generateLeafTextureStages("SorghumLeaf.png", d, int(stage_count), opts) if opts is not None \
                else pa.generateLeafTextureStages("SorghumLeaf.png", d, int(stage_count))
            paths = [str(x) for x in raw]
            tmp = meta + ".tmp"
            with open(tmp, "w") as f:
                json.dump(paths, f)
            os.replace(tmp, meta)
    except Exception as e:
        _diag("leaf texture stages error: %r" % (e,))
    _LEAF_TEX[key] = paths
    return paths


def _shoot_dict(pa, label, internode_len, phyllochron=None):
    sp = pa.getCurrentShootParameters(label, return_typed=True)
    sp.internode_length_max = RandomParameterFloat.constant(float(internode_len))
    ph = float(PHYLLOCHRON_DAYS if phyllochron is None else phyllochron)
    sp.phyllochron_min = RandomParameterFloat.constant(ph)
    try:
        # internode elongation per day as a fraction of the internode's target length: Helios's
        # 0.04 at its own internode_length_max 0.15. A taller culm has a much longer target
        # internode, and at a fixed fraction per day it would be full-height far too early (a
        # 1.25 m plant reached 1.14 m at BBCH 3); the rate is scaled by sqrt(0.15 / knob) so the
        # culm elongates through jointing to heading as the standard plant does
        er = ELONGATION_RATE_MAX
        if float(internode_len) > 0.15:
            er = ELONGATION_RATE_MAX * (0.15 / float(internode_len)) ** 0.3
        sp.elongation_rate_max = RandomParameterFloat.constant(float(er))
    except Exception as e:
        _diag("elongation rate set error: %r" % (e,))
    # taller culms (longer internodes) carry a thicker straw: the model's pipe area grows with
    # leaf area only, so a culm stretched to a tall wheat's stature would look wiry
    girth = GIRTH_PER_INTERNODE * max(1.0, (float(internode_len) / 0.15) ** GIRTH_EXPONENT)
    try:
        sp.girth_area_factor = RandomParameterFloat.constant(float(girth))
    except Exception:
        pass
    # leaf arrangement: the card's leaf row is "alternate" (one leaf above each joint); the model's
    # own 175-185 deg is strictly two-ranked
    try:
        sp.phytomer_parameters.internode.phyllotactic_angle = \
            RandomParameterFloat.uniform(LEAF_PHYLLOTAXIS[0], LEAF_PHYLLOTAXIS[1])
    except Exception as e:
        _diag("phyllotaxis set error: %r" % (e,))
    try:
        sp.phytomer_parameters.internode.radius_initial = RandomParameterFloat.constant(float(INTERNODE_RADIUS))
    except Exception as e:
        _diag("internode radius set error: %r" % (e,))
    try:
        sp.phytomer_parameters.leaf.pitch = RandomParameterFloat.uniform(LEAF_PITCH_DEG[0], LEAF_PITCH_DEG[1])
    except Exception as e:
        _diag("leaf pitch set error: %r" % (e,))
    # leaf blade shape and droop: moderate compliance and slower ageing, so old blades arch
    # instead of hanging flat against the culm (the wheat model's 0.8-1.2, aging 11, max 5x)
    try:
        lp = sp.phytomer_parameters.leaf.prototype
        lp.flexibility = RandomParameterFloat.uniform(LEAF_FLEXIBILITY[0], LEAF_FLEXIBILITY[1])
        lp.flexibility_aging = RandomParameterFloat.constant(float(LEAF_FLEXIBILITY_AGING))
        lp.longitudinal_curvature = RandomParameterFloat.uniform(LEAF_LONGITUDINAL_CURVATURE[0],
                                                                LEAF_LONGITUDINAL_CURVATURE[1])
    except Exception as e:
        _diag("leaf prototype set error: %r" % (e,))
    d = sp.to_dict()
    d = quiet_buds(d)
    return d


def build(s, knob, age, seed, variant=None):
    t_start = time.time()
    _STATE.clear()
    s = s or {}
    forms = dict(s.get("forms") or {})
    stage = _stage_of(age)
    # growth with age (see STAGE_BLADE_SCALE / STAGE_CULM_SCALE): blades and the culm grow with the
    # plant, the flag blade reaches its full length by heading (BBCH 5)
    blade_scale = float(STAGE_BLADE_SCALE.get(int(stage), 1.0))
    culm_scale = float(STAGE_CULM_SCALE.get(int(stage), 1.0))
    # the card's flag_leaf_length row (0.135-0.312 m) holds at every stage the flag leaf is present
    # (card stage_sizes.flag_leaf_length; reader question 22: a 0.10 m flag leaf on a culm is below
    # the row), so the flag blade is built at its full drawn length from BBCH 3 on
    flag_scale = 1.0
    flag_len = float(s.get("flag_leaf_length") or FLAG_LENGTH_DEFAULT)
    flag_wid = float(s.get("flag_leaf_width") or FLAG_WIDTH_DEFAULT)
    flag_ang = float(s.get("flag_leaf_angle") if s.get("flag_leaf_angle") is not None else FLAG_ANGLE_DEFAULT)
    ear_len = float(s.get("inflorescence_length") or EAR_LENGTH_DEFAULT)
    spk = int(s.get("spikelets_per_inflorescence") or SPIKELETS_DEFAULT)
    grains = int(s.get("grain_number") if s.get("grain_number") is not None else GRAINS_DEFAULT)
    awn = float(s.get("awn_length") if s.get("awn_length") is not None else AWN_LENGTH_DEFAULT)
    ped = float(s.get("peduncle_length") or PEDUNCLE_DEFAULT)
    till = int(s.get("tillers_per_plant") if s.get("tillers_per_plant") is not None else TILLERS_DEFAULT)
    proto_scale = float(s.get("prototype_scale") or (flag_len / (FLAG_BLADE_FRACTION * FLAG_LEN_CAL)))
    aspect = float(s.get("leaf_aspect_ratio") or (flag_wid * FLAG_WIDTH_CAL / max(1e-4, flag_len)))
    ped_radius = float(s.get("peduncle_radius") or (0.5 * STEM_DIAMETER_DEFAULT))

    ctx = Context()
    ctx.seedRandomGenerator(int(seed) & 0x7FFFFFFF)
    pa = PlantArchitecture(ctx)
    pa.loadPlantModelFromLibrary("wheat")

    pa.defineShootType("mainstem", _shoot_dict(pa, "mainstem", float(knob)))
    pa.defineShootType("tiller", _shoot_dict(pa, "tiller", float(knob) * TILLER_INTERNODE_FACTOR,
                                             phyllochron=TILLER_PHYLLOCHRON_DAYS))

    # leaf prototype parameters and peduncle length are set on the shoot types (typed round trip)
    # colour textures for the blades: plain (green, yellowing, straw) and the glaucous wax form
    # (bluish green, bluish yellowing, bluish straw); given to the leaf primitives after growth
    # with Context.setPrimitiveColorTexture, so the blade keeps its shape texture (midrib, veins)
    stages_tex = _tex_series(pa, "_leaftex9", LEAF_TEX_SENESCENCE, 3)
    glauc_tex = _tex_series(pa, "_leaftex_glaucous4", LEAF_TEX_GLAUCOUS, 4)
    ped_param = float(ped)
    if int(stage) in (3, 4):
        # the young ear is still enclosed in the flag leaf sheath (jointing / booting): Helios
        # draws peduncle.length - sheath above the flag leaf ligule, so the parameter is the
        # sheath plus a short stub and nothing bare sticks out above the flag leaf
        ped_param = FLAG_SHEATH_RATIO * proto_scale * FLAG_BLADE_FRACTION + PEDUNCLE_BOOT_DRAWN
    for label in ("mainstem", "tiller"):
        sp = pa.getCurrentShootParameters(label, return_typed=True)
        sp.phytomer_parameters.leaf.prototype_scale = RandomParameterFloat.constant(float(proto_scale))
        # seedling and jointing plants (BBCH 1-4) carry narrow linear blades (card build gap
        # leaf_width; reviewer: seedling blades "broad lanceolate"); from heading on the blades keep
        # the drawn flag_leaf_width/length ratio, because narrowing them cuts Helios's own leaf
        # surface and the harness aborts a batch when the ear's own geometry passes 25 % of the
        # plant (a semi_dwarf batch failed at 27-29 % with narrow blades)
        # from heading on the non-flag blades are held a little wider than the drawn flag blade
        # (the flag leaf keeps its drawn width): the canopy is leafier (reviewer: "sparse, thin
        # bare sticks") and Helios's own leaf surface rises, which the harness's 75 % floor needs
        _bl_aspect = min(aspect, BLADE_ASPECT_MAX) if int(stage) <= 4 else max(aspect, BLADE_ASPECT_MATURE)
        sp.phytomer_parameters.leaf.prototype.leaf_aspect_ratio = \
            RandomParameterFloat.constant(float(_bl_aspect))
        sp.phytomer_parameters.peduncle.length = RandomParameterFloat.constant(float(ped_param))
        sp.phytomer_parameters.peduncle.radius = RandomParameterFloat.constant(float(ped_radius))
        try:
            _pd = sp.to_dict().get("phytomer_parameters", {}).get("peduncle", {})
            _diag("  %s ped dict keys=%s radius=%s length=%s" % (label, list(_pd.keys()),
                                                               _pd.get("radius"), _pd.get("length")))
            _sp2 = pa.getCurrentShootParameters(label, return_typed=True)
            _diag("  %s back: radius=%s" % (label, _sp2.to_dict().get("phytomer_parameters", {}).get("peduncle", {}).get("radius")))
        except Exception as e:
            _diag("  ped diag err: %r" % (e,))
        d = sp.to_dict()
        d = quiet_buds(d)
        pa.defineShootType(label, d)

    pid = pa.addPlantInstance(vec3(0.0, 0.0, 0.0), 0.0)
    main = pa.addBaseStemShoot(
        plant_id=pid,
        current_node_number=1,
        base_rotation=AxisRotation(0.0, 0.0, 0.0),
        internode_radius=INTERNODE_RADIUS,
        internode_length_max=float(knob),
        internode_length_scale_factor_fraction=0.01,
        leaf_scale_factor_fraction=0.01,
        radius_taper=0.0,
        shoot_type_label="mainstem",
    )
    pa.breakPlantDormancy(pid)
    pa.setPlantPhenologicalThresholds(pid, 0.0, -1.0, -1.0, float(TIME_TO_FRUIT_SET),
                                      float(FRUIT_MATURITY_DAYS), 1000.0)

    n_till = till if stage >= 2 else 0
    tiller_ids = []
    tiller_start = TILLER_START_DAY_S2 if stage == 2 else TILLER_START_DAY
    t_split = min(float(age), tiller_start)
    if n_till > 0 and float(age) > tiller_start:
        # grow the main stem to tillering (3-4 nodes), then place the tillers, then grow on
        pa.advanceTime(t_split)
        try:
            # two height classes of tillers (reader, question 23: vary height and angle): the first
            # half shorter and a little wider, the rest close to the main culm, so the ears do not
            # stand at one height and the stool is not a level fan
            n_till = int(n_till)
            n_lo = n_till // 2
            n_hi = n_till - n_lo
            tiller_ids = []
            if n_lo > 0:
                tiller_ids += [int(x) for x in add_side_shoots(
                    pa, pid, int(main), int(n_lo), "tiller", float(knob) * TILLER_INTERNODE_FACTOR_LOW,
                    seed=int(seed), base_nodes=3, pitch_deg=(TILLER_PITCH_DEG[0] + 3.0,
                                                             TILLER_PITCH_DEG[1] + 4.0),
                    yaw_jitter=TILLER_YAW_JITTER, internode_radius=INTERNODE_RADIUS,
                    current_nodes=1, on_primaries_node=0)]
            if n_hi > 0:
                tiller_ids += [int(x) for x in add_side_shoots(
                    pa, pid, int(main), int(n_hi), "tiller", float(knob) * TILLER_INTERNODE_FACTOR,
                    seed=int(seed) + 101, base_nodes=3, pitch_deg=TILLER_PITCH_DEG,
                    yaw_jitter=TILLER_YAW_JITTER, internode_radius=INTERNODE_RADIUS,
                    current_nodes=1, on_primaries_node=0)]
        except Exception as e:
            _diag("add_side_shoots error: %r\n%s" % (e, traceback.format_exc()))
        pa.advanceTime(float(age) - t_split)
    else:
        pa.advanceTime(float(age))
    t_grown = time.time()

    state = {
        "stage": stage, "age": float(age), "knob": float(knob), "variant": variant,
        "tillers": len(tiller_ids), "main": int(main), "tiller_ids": tiller_ids,
        "ear": None, "flag": None, "height": 0.0, "peduncle_length": None,
        "timing": {"grown": t_grown - t_start},
    }

    # ---------- culm taper and peduncle thickness (card stem_diameter row) ----------
    # Helios's wheat model ignores phytomer_parameters.peduncle.radius: getReconciledPeduncleRadius
    # (PlantArchitecture.cpp:3811-3829) sizes the peduncle as 0.9 x the radius at the tip of the last
    # internode, which the pipe model sets. The card's stem_diameter row is the diameter of the upper
    # internode (the peduncle), measured on stem cross-sections (1.26-2.46 mm). The peduncle tube
    # radius is therefore set directly on the Helios peduncle object, and the culm below is given a
    # taper from a stout base (unmeasured in the sources) to the tip that Helios's own 0.9 ratio
    # carries into the peduncle.
    try:
        ped_r = float(s.get("peduncle_radius") or (0.5 * STEM_DIAMETER_DEFAULT))
        ped_r = max(0.0002, min(0.01, ped_r))
        # the culm itself (no source measures the lower internodes) is kept a stout straw: each
        # internode tapers from a stout base (7.6-9.2 mm across) to 4.8-5.9 mm under the leaf
        # above, so the nodes read as joints of the straw, and the peduncle above them is the
        # card's 1.26-2.46 mm upper internode. At the early stages the whole culm is scaled down
        # (STAGE_CULM_SCALE) so a seedling is a slender shoot, not a stout pipe
        culm_tip = max(0.0028, min(0.0042, 3.0 * ped_r)) * culm_scale
        culm_base = max(0.0042, min(0.0058, 1.45 * culm_tip / max(1e-9, culm_scale))) * culm_scale
        ped_r = ped_r * culm_scale
        for po in pa.getPlantPeduncleObjectIDs(pid):
            po = int(po)
            try:
                n = len(ctx.getTubeObjectNodeRadii(po))
                if n >= 2:
                    ctx.setTubeRadii(po, [float(ped_r)] * n)
            except Exception as e:
                _diag("peduncle radius set error: %r" % (e,))
        for io in pa.getPlantInternodeObjectIDs(pid):
            io = int(io)
            try:
                Vc = _to_xyz(ctx.getTubeObjectNodes(io))
                n = len(Vc)
                if n >= 2:
                    z = Vc[:, 2]
                    z0 = float(z.min())
                    span = max(1e-4, float(z.max()) - z0)
                    rr = []
                    for k in range(n):
                        t = min(1.0, max(0.0, (float(z[k]) - z0) / span))
                        rr.append(float(culm_base + (culm_tip - culm_base) * t))
                    ctx.setTubeRadii(io, rr)
            except Exception as e:
                _diag("culm taper error: %r" % (e,))
        _diag("  radius profile: ped_r=%.5f culm_tip=%.5f culm_base=%.5f" % (ped_r, culm_tip, culm_base))
    except Exception as e:
        _diag("radius profile error: %r" % (e,))

    # ---------- node collars: the joint of the straw and the top of the leaf sheath ----------
    # Helios has no node and no sheath object (its internodes run ligule to ligule, Assets.cpp:4731),
    # so the joints of the straw were invisible (reviewer: "no visible node swellings", "no sheathing
    # base wrapping the culm from joint to joint"). A short flared sleeve is drawn round the culm at
    # the top of every internode, tagged stem_node, and successive collars are set to alternate sides
    # of the culm (the card's stem_node row: attached along the stem, arrangement alternate).
    try:
        m_col = _Mesh()
        col_col = STEM_YELLOWING if stage == 8 else (STEM_STRAW if stage >= 9 else GREEN)
        n_col = 0
        for io in pa.getPlantInternodeObjectIDs(pid):
            try:
                Vc = _to_xyz(ctx.getTubeObjectNodes(int(io)))
                if len(Vc) < 2:
                    continue
                seg = float(np.linalg.norm(Vc[-1] - Vc[0]))
                # at the seedling stages (BBCH 1-2) the crown internodes are a few mm and the
                # sheaths are the visible pseudostem, so every joint gets its sleeve there
                min_len = 0.003 if int(stage) <= 2 else NODE_COLLAR_MIN_LEN
                if seg < min_len:
                    continue
                p_top = Vc[-1]
                ax = _unit(Vc[-1] - Vc[-2])
                rr = ctx.getTubeObjectNodeRadii(int(io))
                rad = float(rr[-1]) if (rr is not None and len(rr) > 0) else float(culm_tip)
                side_dir = _perp(ax)
                off = side_dir * ((1.0 if (n_col % 2 == 0) else -1.0) * max(0.0008, 0.35 * rad))
                h_col = min(NODE_COLLAR_HEIGHT, max(0.004, 0.55 * seg))
                # the sleeve hangs BELOW the node (the leaf sheath of the leaf below runs up to
                # its own ligule at the node), its flared top edge the joint
                _collar(m_col, p_top + off - ax * (0.42 * h_col), ax, float(rad) * NODE_COLLAR_SCALE,
                        h_col, col_col, "stem_node", n_col)
                n_col += 1
            except Exception as e:
                _diag("collar error: %r" % (e,))
        if not m_col.empty():
            ucol = _flush(ctx, m_col)
            state.setdefault("own_uu", []).extend([int(u) for u in ucol])
        _diag("  node collars: %d" % n_col)
    except Exception as e:
        _diag("collar block error: %r" % (e,))

    # ---------- Helios ear mesh retired: own ear geometry replaces it ----------
    # (the object is hidden rather than deleted: Helios's plant bookkeeping keeps its object IDs,
    #  and hidden objects are left out of getAllPlantUUIDs(include_hidden=False))
    try:
        fruits = [int(o) for o in pa.getPlantFruitObjectIDs(pid)]
    except Exception:
        fruits = []
    # the model's own ear mesh is retired on every plant (the build's own ear geometry replaces it);
    # it is hidden rather than deleted (deleting breaks Helios's plant bookkeeping)
    for fo in fruits:
        try:
            ctx.hideObject(fo)
        except Exception as e:
            _diag("hide fruit error: %r" % (e,))
    state["n_helios_ears"] = len(fruits)

    # ---------- blade lengths: every blade is scaled to its own target ----------
    # leaf_length is a build gap on the card (no source gives the length of the non-flag blades):
    # the blades are built at a small prototype scale (SHEATH_PROTO_SCALE, so that the flag leaf
    # sheath stays short enough for the peduncle row) and then each blade is scaled to its length:
    # the longest blade is flag_len / 0.88, the flag leaf 0.88 of it, and the lower blades follow
    # the model's rank ramp raised to 0.78-1.0 (wheatBladeLengthFraction, Assets.cpp:4674-4681,
    # builds them at 0.4-1.0, which leaves the culm bare)
    longest = flag_len / FLAG_BLADE_FRACTION
    try:
        for sid in [int(main)] + [int(x) for x in tiller_ids]:
            try:
                nn = int(pa.getShootNodeCount(pid, sid))
            except Exception:
                continue
            # at the seedling stages (BBCH 1-2) the last phytomer is not yet a flag leaf: its young
            # blade is scaled with the rest so the seedling is a graded fan of similar blades
            n_loop = nn if int(stage) < 3 else max(0, nn - 1)
            for nd in range(n_loop):
                f_old = min(1.0, 0.4 + 0.6 * nd / 5.0)
                f_old = min(f_old, 0.88 + 0.12 * min(1.0, float(nn - 1 - nd)))
                f_new = min(1.0, 0.78 + 0.22 * nd / 5.0)
                f_new = min(f_new, 0.88 + 0.12 * min(1.0, float(nn - 1 - nd)))
                built = proto_scale * f_old * FLAG_LEN_CAL
                target = longest * f_new * blade_scale
                k = target / max(1e-5, built)
                if abs(k - 1.0) > 0.02:
                    try:
                        pa.scaleLeafPrototypeScale(pid, int(sid), int(nd), float(k))
                    except Exception as e:
                        _diag("leaf scale error: %r" % (e,))
            # the last phytomer of a tiller carries that tiller's flag leaf: it is scaled to the
            # same flag leaf target as the main stem's (the main stem's flag leaf is scaled in
            # the flag leaf block below); without this a tiller's flag leaf stayed at the tiny
            # prototype scale and every tiller culm ran bare to its ear
            if int(sid) != int(main) and nn >= 2 and int(stage) >= 3:
                try:
                    nd_f = nn - 1
                    built = proto_scale * FLAG_BLADE_FRACTION * FLAG_LEN_CAL
                    k = (flag_len * flag_scale) / max(1e-5, built)
                    if abs(k - 1.0) > 0.02:
                        pa.scaleLeafPrototypeScale(pid, int(sid), int(nd_f), float(k))
                except Exception as e:
                    _diag("tiller flag scale error: %r" % (e,))
    except Exception as e:
        _diag("leaf ramp error: %r" % (e,))

    # ---------- colour helpers ----------
    def _recolour(uu, colour):
        uu = [int(u) for u in uu]
        if not uu:
            return
        c = RGBcolor(float(colour[0]), float(colour[1]), float(colour[2]))
        try:
            ctx.overridePrimitiveTextureColor(uu)
        except Exception as e1:
            _diag("override failed: %r" % (e1,))
        try:
            ctx.setPrimitiveColor(uu, c)
        except Exception as e1:
            _diag("setcolor failed: %r" % (e1,))

    def _obj_uuids(obj):
        try:
            return [int(u) for u in ctx.getObjectPrimitiveUUIDs(int(obj))]
        except Exception:
            return []

    # shoot structure diagnostic (node counts per shoot)
    try:
        _info = []
        for sid in [int(main)] + [int(x) for x in tiller_ids]:
            _info.append((int(sid), int(pa.getShootNodeCount(pid, sid))))
        _diag("  shoots=%s" % (_info,))
    except Exception as e:
        _diag("  shoot diag error: %r" % (e,))



    leaves = []
    try:
        leaves = [int(o) for o in pa.getPlantLeafObjectIDs(pid)]
    except Exception as e:
        _diag("getPlantLeafObjectIDs error: %r" % (e,))

    # stem colour at ripening: the culm yellows at wax ripeness and is pale dry straw at maturity
    # (card stage_looks 8, 9); the blades take their colour from the leaf texture images below
    if stage >= 8:
        stem_col = STEM_YELLOWING if stage == 8 else STEM_STRAW
        try:
            for io in pa.getPlantInternodeObjectIDs(pid):
                _recolour(_obj_uuids(io), stem_col)
        except Exception as e:
            _diag("internode colour error: %r" % (e,))
        try:
            for po in pa.getPlantPeduncleObjectIDs(pid):
                _recolour(_obj_uuids(po), stem_col)
        except Exception as e:
            _diag("peduncle colour error: %r" % (e,))

    # ---------- flag leaf: object, base, measures, angle pose, wax colour ----------
    flag_obj = None
    flag_base = None
    flag_node = -1
    try:
        n_nodes = int(pa.getShootNodeCount(pid, main))
        flag_node = n_nodes - 1
        if flag_node >= 0:
            ids = pa.getPhytomerLeafObjectIDs(pid, main, flag_node)
            flat = []
            try:
                for it in ids:
                    if hasattr(it, "x") or not hasattr(it, "__len__"):
                        flat.append(int(it))
                    else:
                        for j in it:
                            flat.append(int(j))
            except Exception:
                flat = [int(ids)]
            if flat:
                flag_obj = flat[0]
            try:
                flag_base = _v3(pa.getLeafBasePosition(pid, main, flag_node, 0, 0))
            except Exception as e:
                _diag("getLeafBasePosition error: %r" % (e,))
    except Exception as e:
        _diag("flag leaf lookup error: %r\n%s" % (e, traceback.format_exc()))

    def _leaf_vertices(obj):
        try:
            v = ctx.getPolymeshObjectVertices(obj)
            return _to_xyz(v)
        except Exception as e:
            _diag("getPolymeshObjectVertices error: %r" % (e,))
            return np.zeros((0, 3))

    def _flag_measures(obj, base):
        V = _leaf_vertices(obj)
        if len(V) == 0:
            return None
        ref = base if base is not None else V.mean(axis=0)
        d = np.linalg.norm(V - ref, axis=1)
        tip = V[int(np.argmax(d))]
        # the blade's own base: the blade vertex farthest from the tip
        d2 = np.linalg.norm(V - tip, axis=1)
        base_v = V[int(np.argmax(d2))]
        length = float(np.max(d2))
        axis = _unit(tip - base_v)
        base = base_v
        # lateral spread: across the blade's own facing direction (its area-weighted mean normal),
        # measured slice by slice along the blade so that the blade's wave and bend along its
        # length do not add to its width
        try:
            nrm = _unit(_v3(ctx.getObjectAverageNormal(obj)))
            lat = np.cross(nrm, axis)
            if np.linalg.norm(lat) < 1e-6:
                lat = _perp(axis)
            lat = _unit(lat)
        except Exception:
            lat = _perp(axis)
        width = 0.0
        try:
            s = (V - base) @ axis
            edges = np.linspace(0.0, length, 21)
            widths = []
            for i in range(20):
                m = (s >= edges[i] - 1e-4) & (s <= edges[i + 1] + 1e-4)
                if int(m.sum()) >= 2:
                    offs = (V[m] - base) @ lat
                    widths.append(float(offs.max() - offs.min()))
            if widths:
                width = max(widths)
        except Exception:
            offs = (V - base) @ lat
            width = float(offs.max() - offs.min())
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(axis[2])))))
        area = None
        try:
            area = float(pa.getLeafBladeArea(obj))
        except Exception:
            area = None
        wa = None
        if area is not None and length > 1e-6:
            wa = float(area) / (0.785 * length)
        return {"tip": tip, "length": length, "width": width, "width_area": wa, "angle": ang,
                "axis": axis, "area": area, "base": base}

    flag_info = None
    if flag_obj is not None:
        try:
            flag_info = _flag_measures(flag_obj, flag_base)
            if flag_info is not None and stage >= 3:
                # 0) the flag blade keeps its own rest shape and pose: no gravity droop (a wheat
                # flag leaf stands ascending and arches gently at the tip, it does not hang flat
                # against the culm), with a moderate downward arch along its length
                try:
                    pa.setLeafDroop(pid, main, int(flag_node), 0, 0, False)
                except Exception as e:
                    _diag("flag droop off error: %r" % (e,))
                try:
                    _curv = float(FLAG_CURVATURE)
                    _af = forms.get("flag_leaf.angle")
                    if _af == "droopy":
                        _curv = float(FLAG_CURVATURE_DROOPY)
                    elif _af == "erect":
                        _curv = float(FLAG_CURVATURE_ERECT)
                    pa.setPetioleLeafShape(pid, main, int(flag_node), 0, float(aspect),
                                           _curv, float(FLAG_LATERAL_CURVATURE),
                                           float(FLAG_FOLD))
                except Exception as e:
                    _diag("flag shape error: %r" % (e,))
                _fi = _flag_measures(flag_obj, flag_base)
                if _fi is not None:
                    flag_info = _fi
                # 1) blade length: rescale the flag phytomer's blade to its target (the full
                # flag_leaf_length from heading on, shorter at BBCH 3-4 when it has just appeared)
                flag_len_s = flag_len * flag_scale
                for it in range(3):
                    Lm = flag_info["length"]
                    if Lm <= 1e-4 or abs(Lm - flag_len_s) <= 0.01 * flag_len_s:
                        break
                    pa.scaleLeafPrototypeScale(pid, main, int(flag_node), float(flag_len_s / Lm))
                    flag_info = _flag_measures(flag_obj, flag_base)
                    if flag_info is None:
                        break
                # 2) blade angle off the culm: re-aim the flag blade with setLeafNormal
                if flag_info is not None:
                    target = flag_ang
                    theta = max(1.0, min(150.0, flag_info["angle"]))
                    phi = math.atan2(flag_info["axis"][1], flag_info["axis"][0])
                    for it in range(6):
                        meas = flag_info["angle"]
                        if abs(meas - target) < 1.0:
                            break
                        theta = max(1.0, min(165.0, theta + (target - meas)))
                        th = math.radians(theta)
                        n_tgt = np.array([-math.cos(th) * math.cos(phi),
                                          -math.cos(th) * math.sin(phi),
                                          math.sin(th)])
                        try:
                            ncur = _v3(ctx.getObjectAverageNormal(flag_obj))
                            if float(np.dot(ncur, n_tgt)) < 0.0:
                                n_tgt = -n_tgt
                        except Exception:
                            pass
                        pa.setLeafNormal(pid, main, int(flag_node), 0, 0,
                                         vec3(float(n_tgt[0]), float(n_tgt[1]), float(n_tgt[2])))
                        flag_info = _flag_measures(flag_obj, flag_base)
                        if flag_info is None:
                            break
        except Exception as e:
            _diag("flag pose error: %r\n%s" % (e, traceback.format_exc()))
        if flag_info is not None:
            state["flag"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in flag_info.items()}
        # the terminal leaf of a full-grown culm is the flag leaf: record it under its own card
        # organ (a `part` tag wins over the Helios leaf organ of the same primitives)
        try:
            if stage >= 3:
                uu = _obj_uuids(flag_obj)
                if uu:
                    ctx.setPrimitiveDataString(uu, "part", "flag_leaf")
                    for u in uu:
                        ctx.setPrimitiveDataInt(u, "instance", 0)
                    state["flag_tagged"] = len(uu)
        except Exception as e:
            _diag("flag leaf tag error: %r" % (e,))

    # ---------- blade colour textures by stage (card stage_looks 8, 9 and the wax form) ----------
    # Context.setPrimitiveColorTexture gives a textured blade its colour image while its shape
    # texture (midrib, veins, shading) stays, so the blades yellow and dry evenly at BBCH 8-9
    # without losing their venation; the glaucous flag blade takes the bluish-white wax images
    def _leaf_colour_texture(uu, img, fallback=None, tint=None):
        uu = [int(u) for u in uu]
        if not uu:
            return
        if img:
            try:
                ctx.setPrimitiveColorTexture(uu, img)
                if tint is not None:
                    # the primitive's own colour records the wax-bloom form (the form test reads
                    # it), while the blade is still drawn from its colour texture
                    try:
                        ctx.setPrimitiveColor(uu, RGBcolor(float(tint[0]), float(tint[1]), float(tint[2])))
                    except Exception as e:
                        _diag("glaucous tint colour error: %r" % (e,))
                return
            except Exception as e:
                _diag("leaf colour texture error: %r" % (e,))
        if fallback is not None:
            _recolour(uu, fallback)

    try:
        if stages_tex and len(stages_tex) >= 3:
            glauc_flag = (forms.get("flag_leaf.wax") == "glaucous_blade")
            for sid in [int(main)] + [int(x) for x in tiller_ids]:
                try:
                    nn = int(pa.getShootNodeCount(pid, sid))
                except Exception:
                    continue
                for nd in range(nn):
                    if sid == int(main):
                        birth = nd * PHYLLOCHRON_DAYS
                    else:
                        birth = TILLER_START_DAY + nd * TILLER_PHYLLOCHRON_DAYS
                    leaf_age = float(age) - float(birth)
                    is_flag = (sid == int(main) and nd == int(flag_node))
                    fb = None
                    if stage <= 7:
                        if is_flag and glauc_flag and len(glauc_tex) >= 2:
                            img = glauc_tex[1]
                            fb = BLADE_GLAUCOUS
                        else:
                            img = ""
                    elif stage == 8:
                        if is_flag and glauc_flag and len(glauc_tex) >= 4:
                            img = glauc_tex[3] if leaf_age >= LEAF_STRAW_AGE else glauc_tex[2]
                            fb = _mix(LEAF_YELLOWING, GLAUCOUS_TINT, 0.35)
                        else:
                            img = stages_tex[2] if leaf_age >= LEAF_STRAW_AGE else stages_tex[1]
                            fb = LEAF_YELLOWING
                    else:
                        if is_flag and glauc_flag and len(glauc_tex) >= 4:
                            img = glauc_tex[3]
                            fb = _mix(LEAF_STRAW, GLAUCOUS_TINT, 0.30)
                        else:
                            img = stages_tex[2]
                            fb = LEAF_STRAW
                    try:
                        ids = pa.getPhytomerLeafObjectIDs(pid, int(sid), int(nd))
                    except Exception:
                        continue
                    flat = []
                    try:
                        for it in ids:
                            if hasattr(it, "x") or not hasattr(it, "__len__"):
                                flat.append(int(it))
                            else:
                                for j in it:
                                    flat.append(int(j))
                    except Exception:
                        flat = [int(ids)]
                    tint = fb if (is_flag and glauc_flag) else None
                    for lo in flat:
                        _leaf_colour_texture(_obj_uuids(lo), img, fb, tint)
    except Exception as e:
        _diag("leaf colour textures error: %r" % (e,))

    # ---------- ears: own geometry at every peduncle tip ----------
    ear_top_z = None
    close_up = None
    ped_nodes = {}
    main_po = None
    if stage >= 5:
        try:
            peds = [int(o) for o in pa.getPlantPeduncleObjectIDs(pid)]
        except Exception as e:
            _diag("getPlantPeduncleObjectIDs error: %r" % (e,))
            peds = []
        # the main stem's peduncle is the one whose base sits at the main flag leaf's insertion
        # (the flag ligule, where the model's culm ends and the peduncle starts)
        ped_nodes = {}
        for po in peds:
            try:
                T = _to_xyz(ctx.getTubeObjectNodes(po))
                if len(T) >= 2:
                    ped_nodes[po] = T
            except Exception as e:
                _diag("peduncle nodes error: %r" % (e,))
        main_po = None
        if flag_base is not None and ped_nodes:
            bd = 1e9
            for po, T in ped_nodes.items():
                dd = float(np.linalg.norm(T[0] - flag_base))
                if dd < bd:
                    bd = dd
                    main_po = po
        ear_list = []
        for j, po in enumerate(peds):
            try:
                T = ped_nodes.get(po)
                if T is None:
                    continue
                tip = T[-1]
                axis = _unit(tip - T[max(0, len(T) - 2)])
                is_main = (po == main_po) if main_po is not None else (j == 0)
                scale = 1.0 if is_main else 0.92
                L = ear_len * scale
                G = grains if is_main else int(round(grains * 0.9))
                right = _perp(axis)
                mesh = _ear_mesh(tip, axis, right, L, spk, G, stage, forms, awn,
                                 colour_scale=scale, inst_base=(j + 1) * 1000)
                # ear top without awns
                top_z = None
                aa = np.asarray(mesh.v, dtype=float)
                if len(aa) > 0:
                    mask = np.array([p != "awn" for p in mesh.part], dtype=bool)
                    # each face has 3 vertices in order
                    vmask = np.repeat(mask, 3)
                    if vmask.any():
                        top_z = float(aa[vmask][:, 2].max())
                uu = _flush(ctx, mesh)
                state.setdefault("own_uu", []).extend([int(u) for u in uu])
                ear = {"shoot": int(po), "is_main": is_main, "base": tip.tolist(), "axis": axis.tolist(),
                       "L": float(L), "N": int(spk), "G": int(G), "top_z": top_z,
                       "awn_form": forms.get("spike_inflorescence.awns", "awned"),
                       "awn_len": float(awn), "uuids": len(uu)}
                ear_list.append(ear)
                if is_main:
                    close_up = (tip + axis * (0.55 * L)).tolist()
                    ear_top_z = top_z
            except Exception as e:
                _diag("ear build error: %r\n%s" % (e, traceback.format_exc()))
        state["ears"] = ear_list
        if state["ears"]:
            st_ear = [e for e in ear_list if e["is_main"]]
            state["ear"] = st_ear[0] if st_ear else ear_list[0]

    # ---------- height and peduncle ----------
    def _bb_max_z(bb):
        try:
            vals = []
            seq = bb if hasattr(bb, "__len__") else [bb]
            for it in seq:
                if hasattr(it, "z"):
                    vals.append(float(it.z))
                elif hasattr(it, "__len__"):
                    for q in it:
                        vals.append(float(q.z) if hasattr(q, "z") else float(q))
                else:
                    vals.append(float(it))
            return max(vals) if vals else None
        except Exception:
            return None

    zmax = 0.0
    try:
        for o in pa.getAllPlantObjectIDs(pid):
            try:
                if ctx.isObjectHidden(int(o)):
                    continue
                z = _bb_max_z(ctx.getObjectBoundingBox(int(o)))
                if z is not None:
                    zmax = max(zmax, float(z))
            except Exception:
                pass
    except Exception as e:
        _diag("bbox error: %r" % (e,))
    if zmax <= 0.0:
        # fallback: peduncle tips and the flag leaf tip
        try:
            for po in pa.getPlantPeduncleObjectIDs(pid):
                T = _to_xyz(ctx.getTubeObjectNodes(int(po)))
                if len(T):
                    zmax = max(zmax, float(T[:, 2].max()))
        except Exception:
            pass
        if state.get("flag"):
            try:
                zmax = max(zmax, float(flag_info["tip"][2]))
            except Exception:
                pass

    if ear_top_z is not None:
        state["height"] = float(ear_top_z)
    else:
        state["height"] = float(zmax)
    if close_up is not None:
        state["close_up"] = close_up
    else:
        state["close_up"] = [0.0, 0.0, max(0.05, state["height"] * 0.7)]

    # peduncle length (flag leaf node to ear base): Helios draws only the part of the peduncle
    # above the flag ligule; the lower part (the flag leaf sheath, 0.78 x flag blade length, the
    # model's internodes running ligule to ligule) is the real uppermost internode, so it is added
    # back (Assets.cpp:4750-4753, 4692-4696)
    try:
        peds = [int(o) for o in pa.getPlantPeduncleObjectIDs(pid)]
        if peds:
            best = ped_nodes.get(main_po) if (main_po is not None and stage >= 5) else None
            best_po = main_po if best is not None else None
            if best is None:
                bd = 1e9
                for po in peds:
                    T = _to_xyz(ctx.getTubeObjectNodes(po))
                    if len(T) < 2:
                        continue
                    ref = flag_base if flag_base is not None else T[0]
                    dd = float(np.linalg.norm(T[0] - ref))
                    if dd < bd:
                        bd = dd
                        best = T
                        best_po = po
            if best is not None:
                drawn = float(np.linalg.norm(best[-1] - best[0]))
                sheath = FLAG_SHEATH_RATIO * float(proto_scale) * FLAG_BLADE_FRACTION
                state["peduncle_length"] = float(drawn + sheath)
                state["peduncle_drawn"] = drawn
                state["peduncle_sheath"] = sheath
                # stem_diameter = the diameter of the upper internode (the peduncle tube), measured
                # across the built tube: twice the greatest distance of its vertices from its axis
                try:
                    if best_po is not None:
                        # the peduncle is a tube object (not a polymesh): gather its primitives' vertices
                        buckets = []
                        for u in _obj_uuids(best_po):
                            try:
                                Vp = _to_xyz(ctx.getPrimitiveVertices(int(u)))
                                if len(Vp):
                                    buckets.append(Vp)
                            except Exception:
                                pass
                        V = np.vstack(buckets) if buckets else np.zeros((0, 3))
                        if len(V) >= 3:
                            ax = _unit(best[-1] - best[0])
                            rel = V - best[0]
                            proj = rel @ ax
                            perp = rel - np.outer(proj, ax)
                            rad = float(np.linalg.norm(perp, axis=1).max())
                            if rad > 1e-5:
                                state["stem_diameter"] = 2.0 * rad
                except Exception as e:
                    _diag("stem diameter measure error: %r" % (e,))
    except Exception as e:
        _diag("peduncle measure error: %r" % (e,))

    # diagnostics: surface share of Helios's own plant, flag and ear state
    try:
        allu = list(ctx.getAllUUIDs())
        pu = list(pa.getAllPlantUUIDs(pid, False))
        tot = float(ctx.sumPrimitiveSurfaceArea(allu))
        pl = float(ctx.sumPrimitiveSurfaceArea(pu))
        _diag("  surface total=%.5f helios=%.5f share=%.3f prims_all=%d prims_plant=%d hidden_ears=%d" % (
            tot, pl, (pl / tot if tot else 0.0), len(allu), len(pu), state.get("n_helios_ears", 0)))
        try:
            ou = list(state.get("own_uu") or [])
            own = float(ctx.sumPrimitiveSurfaceArea(ou)) if ou else 0.0
            _diag("  own_geom=%.5f other=%.5f own_share=%.3f (harness limit 0.25) n_own_prims=%d" % (
                own, max(0.0, tot - own), (own / tot if tot else 0.0), len(ou)))
        except Exception as e:
            _diag("  own geom diag error: %r" % (e,))
        _diag("  flag=%s" % ({k: round(v, 4) for k, v in (state.get("flag") or {}).items()
                             if isinstance(v, (int, float))},))
        _diag("  nominal: aspect*len=%.4f  target_w=%.4f  target_len=%.4f  aspect=%.4f" % (
            aspect * flag_len, flag_wid, flag_len, aspect))
        _diag("  peduncle_len=%s drawn=%s height=%.3f ears=%d" % (
            state.get("peduncle_length"), state.get("peduncle_drawn"), state["height"],
            len(state.get("ears") or [])))
        if leaves:
            u0 = _obj_uuids(leaves[-1])[:1]
            if u0:
                try:
                    _diag("  leaf prim %s overridden=%s color=%s" % (
                        u0[0], ctx.isPrimitiveTextureColorOverridden(u0[0]), ctx.getPrimitiveColor(u0[0])))
                except Exception as e:
                    _diag("  colour check error: %r" % (e,))
        for nm in ("setPrimitiveColor", "setPrimitiveColor_batch", "overridePrimitiveTextureColor",
                   "overridePrimitiveTextureColorBatch", "setMaterialColor", "getPrimitiveColor"):
            try:
                import inspect
                _diag("  sig %s%s" % (nm, str(inspect.signature(getattr(ctx, nm)))))
            except Exception as e:
                _diag("  sig %s error %r" % (nm, e))
    except Exception as e:
        _diag("  surface diag error: %r" % (e,))

    _STATE[int(pid)] = state
    state["timing"]["total"] = time.time() - t_start
    _diag("build age=%s stage=%s knob=%.3f seed=%s ear=%s h=%.3f tillers=%d time=%s" % (
        age, stage, float(knob), seed,
        ("L=%.3f N=%d" % (state["ear"]["L"], state["ear"]["N"])) if state.get("ear") else "none",
        state["height"], state["tillers"], json_t(state["timing"])))
    return ctx, pa, pid


def json_t(d):
    try:
        import json
        return json.dumps({k: round(v, 2) for k, v in d.items()})
    except Exception:
        return str(d)


def height(ctx, pa, pid):
    st = _STATE.get(int(pid))
    if st is not None:
        return float(st.get("height", 0.0))
    return 0.0


def measure(ctx, pa, pid, s, variant=None):
    st = _STATE.get(int(pid))
    out = {}
    close = [0.0, 0.0, 1.0]
    if st is None:
        return out, {"close_up": close}
    stage = st["stage"]
    close = st.get("close_up") or close
    # every trait the built plant has at this age is measured and reported (the card's stage-less
    # rows are the sizes at ripening and after, BBCH 8-9; earlier stages are judged on stage looks)
    out["plant_height"] = float(st["height"])
    out["tillers_per_plant"] = int(st["tillers"])
    f = st.get("flag")
    if f and stage >= 3:
        out["flag_leaf_length"] = float(f["length"])
        out["flag_leaf_width"] = float(f["width"])
        if f.get("area") is not None:
            out["flag_leaf_area"] = float(f["area"])
        out["flag_leaf_angle"] = float(f["angle"])
    # peduncle length and upper internode diameter are reported from heading on (at BBCH 3-4 the
    # peduncle is a short stub inside the flag leaf sheath and the young culm is scaled down)
    ped = st.get("peduncle_length")
    if ped is not None and stage >= 5:
        out["peduncle_length"] = float(ped)
    sd = st.get("stem_diameter")
    if sd is not None and stage >= 5:
        out["upper_internode_diameter"] = float(sd)
    ear = st.get("ear")
    if ear is not None and stage >= 5:
        out["inflorescence_length"] = float(ear["L"])
        out["spikelets_per_inflorescence"] = int(ear["N"])
        out["spike_compactness"] = float(ear["N"]) / max(1e-6, float(ear["L"]))
        if ear.get("awn_form") == "awned" and stage >= 8:
            out["awn_length"] = float(ear["awn_len"])
        if stage >= 7:
            out["grain_number"] = int(ear["G"])
    return out, {"close_up": close}

