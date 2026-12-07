"""Load and validate config/hybrid_astar.yaml."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).parent / "config" / "hybrid_astar.yaml"

# The arena guarantees 0.8 m between obstacles. The padded half-width must stay
# under half of that, or those gaps become impassable (CLAUDE.md, Costmaps).
MAX_PADDED_HALF_WIDTH = 0.4


@dataclass
class VehicleConfig:
    length: float
    width: float
    base_link_to_center: float
    footprint_padding: float
    minimum_turning_radius: float

    @property
    def padded_half_width(self) -> float:
        return self.width / 2 + self.footprint_padding

    @property
    def base_link_clearance(self) -> float:
        """Shortest distance from base_link to the edge of the padded footprint."""
        p = self.footprint_padding
        front = self.length / 2 + self.base_link_to_center + p
        rear = self.length / 2 - self.base_link_to_center + p
        return min(self.padded_half_width, front, rear)


@dataclass
class CostmapConfig:
    resolution: float
    lethal_threshold: int
    allow_unknown: bool
    inflation_radius: float
    cost_scaling_factor: float


@dataclass
class PlannerConfig:
    motion_model_for_search: str
    angle_quantization_bins: int
    primitive_length: float
    non_straight_penalty: float
    change_penalty: float
    cost_penalty: float
    analytic_expansion_ratio: float
    analytic_expansion_max_length: float
    max_iterations: int
    max_planning_time: float
    goal_xy_tolerance: float
    goal_yaw_tolerance: float


@dataclass
class ArenaConfig:
    width: float
    length: float
    zone_size: float
    zone_layout: dict[str, str]
    num_obstacles: list[int]
    obstacle_size: list[float]
    obstacle_clearance: float
    obstacle_wall_clearance: float
    num_standees: int
    standee_size: list[float]
    standee_zone_clearance: float
    standee_clearance: float


@dataclass
class Config:
    vehicle: VehicleConfig
    costmap: CostmapConfig
    planner: PlannerConfig
    arena: ArenaConfig
    warnings: list[str] = field(default_factory=list)


def load_config(path: str | Path | None = None) -> Config:
    with open(path or DEFAULT_CONFIG) as f:
        raw = yaml.safe_load(f)
    try:
        cfg = Config(
            vehicle=VehicleConfig(**raw["vehicle"]),
            costmap=CostmapConfig(**raw["costmap"]),
            planner=PlannerConfig(**raw["planner"]),
            arena=ArenaConfig(**raw["arena"]),
        )
    except TypeError as e:  # unknown or missing key, usually a typo
        raise ValueError(f"Bad config file: {e}") from e
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    """Raise on settings that make the planner unsafe or broken; collect soft warnings."""
    v, c, p = cfg.vehicle, cfg.costmap, cfg.planner
    errors = []

    if v.padded_half_width >= MAX_PADDED_HALF_WIDTH:
        errors.append(
            f"width/2 + footprint_padding = {v.padded_half_width:.3f} m must be < "
            f"{MAX_PADDED_HALF_WIDTH} m, or the 0.8 m gaps between obstacles are impassable.")
    if v.minimum_turning_radius <= 0:
        errors.append("minimum_turning_radius must be positive.")
    if p.motion_model_for_search.upper() != "DUBIN":
        errors.append("motion_model_for_search must be DUBIN (forward only; the car is blind reversing).")
    if p.primitive_length < c.resolution * math.sqrt(2):
        errors.append(f"primitive_length must be >= resolution * sqrt(2) = {c.resolution * math.sqrt(2):.3f} m "
                      "so every expansion leaves its cell.")
    if p.angle_quantization_bins < 8:
        errors.append("angle_quantization_bins is too coarse (< 8).")
    if c.allow_unknown:
        cfg.warnings.append("allow_unknown is true: the planner may route through unmapped space.")
    if c.inflation_radius < v.padded_half_width:
        cfg.warnings.append("inflation_radius is smaller than the padded half-width; paths may hug obstacles.")

    if errors:
        raise ValueError("Invalid config:\n  - " + "\n  - ".join(errors))
