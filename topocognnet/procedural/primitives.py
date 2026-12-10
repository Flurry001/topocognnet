"""Primitive vocabulary for node-first generation: edge shape templates, junction port
templates, multi-pipe layouts and distractor kinds."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import numpy as np


class EdgeShape(str, Enum):
    STRAIGHT       = "straight"
    GENTLE_CURVE   = "gentle_curve"
    S_CURVE        = "s_curve"
    L_BEND         = "l_bend"          # 90 deg bend
    RISER          = "riser"           # depth ramp
    REDUCER        = "reducer"         # radius taper, straight path
    MATERIAL_CHANGE = "material_change" # material switches along the edge


@dataclass
class EdgeTemplate:
    """Geometry and attribute template for one edge; geometry.py renders it to a polyline."""
    shape:    EdgeShape
    radius_at_a:  float
    radius_at_b:  float
    material_a:   str = "UNK"
    material_b:   str = "UNK"
    material_switch_t: float | None = None        # in [0, 1]; None = material_a throughout
    # Each item is (t, off_z, off_y_normal, off_x_normal): arc-length fraction t and an
    # offset normal to the a-b direction.
    control_points: list[tuple[float, float, float, float]] = field(default_factory=list)

    depth_delta:  float = 0.0                     # RISER depth change, m


@dataclass
class JunctionTemplate:
    """Port directions of a junction: outgoing unit vectors in (z, y, x)."""
    name:      str
    port_dirs: list[tuple[float, float, float]]

    @property
    def degree(self) -> int:
        return len(self.port_dirs)


def make_junction_template(name: str, degree: int,
                           port_angles_deg: list[float],
                           plane: Literal["xy", "yz"] = "xy",
                           tilt_z: float = 0.0) -> JunctionTemplate:
    """Build a template from port angles. plane='xy' keeps ports horizontal; tilt_z adds a z tilt."""
    dirs: list[tuple[float, float, float]] = []
    for ang in port_angles_deg:
        rad = np.deg2rad(ang)
        if plane == "xy":
            dy = float(np.cos(rad)); dx = float(np.sin(rad)); dz = tilt_z
        else:                                  # vertical junction in the yz plane
            dz = float(np.cos(rad)); dy = float(np.sin(rad)); dx = 0.0
        v = np.array([dz, dy, dx])
        v /= max(float(np.linalg.norm(v)), 1e-9)
        dirs.append(tuple(v.tolist()))
    if len(dirs) != degree:
        raise ValueError(f"angles len={len(dirs)} != degree {degree}")
    return JunctionTemplate(name=name, port_dirs=dirs)


def junction_T() -> JunctionTemplate:
    return make_junction_template("T", 3, [0.0, 90.0, 180.0])


def junction_Y(symmetric: bool = True) -> JunctionTemplate:
    if symmetric:
        return make_junction_template("Y", 3, [-60.0, 60.0, 180.0])
    return make_junction_template("skew_Y", 3, [-45.0, 70.0, 180.0])


def junction_X() -> JunctionTemplate:
    return make_junction_template("X", 4, [0.0, 90.0, 180.0, 270.0])


def junction_skew_X() -> JunctionTemplate:
    return make_junction_template("skew_X", 4, [0.0, 80.0, 180.0, 260.0])


def junction_5way() -> JunctionTemplate:
    return make_junction_template("five_way", 5, [0.0, 72.0, 144.0, 216.0, 288.0])


def junction_height_diff(deg: int = 3) -> JunctionTemplate:
    """Junction whose ports tilt up or down, so outlets leave at different depths."""
    angles = [0.0, 120.0, 240.0][:deg]
    tilts = [0.4, -0.4, 0.4][:deg]
    dirs: list[tuple[float, float, float]] = []
    for ang, tilt in zip(angles, tilts):
        rad = np.deg2rad(ang)
        v = np.array([tilt, float(np.cos(rad)), float(np.sin(rad))])
        v /= float(np.linalg.norm(v))
        dirs.append(tuple(v.tolist()))
    return JunctionTemplate(name=f"height_diff_{deg}", port_dirs=dirs)


JUNCTION_VOCAB = [
    junction_T, junction_Y,
    lambda: junction_Y(symmetric=False),
    junction_X, junction_skew_X, junction_5way,
    junction_height_diff,
]


class Layout(str, Enum):
    """Multi-pipe arrangements."""
    PARALLEL_2          = "parallel_2"
    PARALLEL_3          = "parallel_3"
    PARALLEL_DIFF_DEPTH = "parallel_diff_depth"
    NEAR_MISS           = "near_miss"           # close but not connected
    REAL_CROSSING       = "real_crossing"       # same depth, connected
    FALSE_CROSSING      = "false_crossing"      # cross in plan view at different depths
    PARALLEL_THEN_CROSS = "parallel_then_cross"
    OBLIQUE_PASS        = "oblique_pass"


class DistractorKind(str, Enum):
    AIR_VOID         = "air_void"
    ROCK             = "rock"
    METAL_PLATE      = "metal_plate"
    BOX_MANHOLE      = "box_manhole"        # adds a STRUCTURE_PORT node
    FALSE_PIPE_FRAG  = "false_pipe_frag"    # short pipe-like fragment
    FRACTURE         = "fracture"
    LAYER_REFLECTOR  = "layer_reflector"


@dataclass
class Distractor:
    """Non-pipe object: not part of the graph."""
    kind:        DistractorKind
    aabb:        tuple[tuple[float, float, float], tuple[float, float, float]]
    material:    str = "ROCK"
    attrs:       dict = field(default_factory=dict)


def sample_edge_template(rng: np.random.Generator, shape: EdgeShape,
                         radius_a: float, radius_b: float | None = None,
                         material: str = "UNK",
                         depth_delta: float = 0.0) -> EdgeTemplate:
    radius_b = radius_b if radius_b is not None else radius_a
    cps: list[tuple[float, float, float, float]] = []
    if shape == EdgeShape.GENTLE_CURVE:
        off = float(rng.uniform(0.03, 0.10))
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        cps.append((0.5, 0.0, sgn * off, 0.0))
    elif shape == EdgeShape.S_CURVE:
        off = float(rng.uniform(0.04, 0.10))
        cps.append((0.33, 0.0, +off, 0.0))
        cps.append((0.67, 0.0, -off, 0.0))
    elif shape == EdgeShape.L_BEND:
        cps.append((0.5, 0.0, 0.0, 0.0))             # marker only; geometry.py renders the bend
    elif shape == EdgeShape.RISER:
        if depth_delta == 0.0:
            depth_delta = float(rng.uniform(0.05, 0.13))
        cps.append((0.5, depth_delta * 0.5, 0.0, 0.0))
    elif shape == EdgeShape.REDUCER:
        if radius_b == radius_a:
            radius_b = radius_a * float(rng.uniform(0.5, 0.8))
    return EdgeTemplate(
        shape=shape, radius_at_a=radius_a, radius_at_b=radius_b,
        material_a=material, material_b=material,
        control_points=cps, depth_delta=depth_delta,
    )


EDGE_SHAPES_BASE = [
    EdgeShape.STRAIGHT,
    EdgeShape.GENTLE_CURVE,
    EdgeShape.S_CURVE,
    EdgeShape.L_BEND,
    EdgeShape.RISER,
    EdgeShape.REDUCER,
]
