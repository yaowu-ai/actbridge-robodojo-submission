"""DeviceCard: the device's geometry and the constants the motion and perception code read.

Primitives read their constants only from here. `sources` says where each value comes from: the device's own
files (URDF, meshes, robot, camera and scene configuration), geometry, or a value set by hand.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArmSpec(_Section):
    base: tuple[float, float, float] = Field(description="Arm mount position in the world frame (m).")


class GripperSpec(_Section):
    fingertip_offset: float = Field(description="Flange origin to fingertip pads along the approach axis (m).")
    open: float = Field(1.0, description="Command value that fully opens the gripper.")
    closed: float = Field(0.0, description="Command value that fully closes the gripper.")
    miss_threshold: float = Field(description="Reading at or below this after closing means nothing is held.")
    max_close_checks: int = Field(description="Control steps a gripper command is held so the fingers finish moving.")


class ReachSpec(_Section):
    tolerance: float = Field(description="Pose error treated as 'reached' (m).")


class ContactSpec(_Section):
    table_clearance: float = Field(description="Never command fingertips closer than this to the support plane (m).")


class Workspace(_Section):
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    def contains(self, point) -> bool:
        return all(lo <= float(value) <= hi for value, (lo, hi) in zip(point, (self.x, self.y, self.z)))


class CameraSpec(_Section):
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    mount_arm: str | None = Field(None, description="Arm whose flange carries the camera; None for a fixed camera.")
    position: tuple[float, float, float] = Field(description="Camera origin in the world (fixed) or flange (mounted) frame.")
    quat: tuple[float, float, float, float] = Field(description="Camera orientation [w, x, y, z], USD convention (looks down -Z).")


class TableSpec(_Section):
    z: float = Field(description="Height of the support surface the arms work on (m).")


class PerceptionSpec(_Section):
    sweep_max_height: float = Field(0.30, description="Highest object top a mask measurement sweeps planes up to (m above the table).")
    sweep_step: float = Field(0.002, description="Spacing of the horizontal planes a mask measurement sweeps (m).")
    footprint_cell: float = Field(0.004, description="Grid cell masks are rasterized into on a plane when views are compared (m).")
    min_mask_pixels: int = Field(30, description="A segmentation mask with fewer pixels than this counts as not found.")
    min_view_agreement: float = Field(0.2, description="Views whose masks' hull cross-section is smaller than this share of one mask's "
                                                      "table footprint are not of the same object; the measurement keeps one view.")
    max_view_color_gap: float = Field(40.0, description="A region found in another view for a pointed object is the same object "
                                                         "only if its mean colour is within this RGB distance of the first view's.")
    show_zoom_max: float = Field(6.0, description="robo.show(crop=...) enlarges a crop at most this many times (and to at most "
                                                  "the camera's own image size).")
    hull_keep: float = Field(0.85, description="An object's top is the highest plane whose hull cross-section keeps this share of the largest.")


class ManipulationSpec(_Section):
    """How a free move is interpolated: one IK solve per control step."""

    hop_length: float = Field(0.03, description="Longest straight hop per control step (m).")
    max_turn_deg: float = Field(10.0, description="Largest wrist rotation per control step (deg).")


class RecoverySpec(_Section):
    """Bringing an arm back whose joints went somewhere the flange-pose control can't recover from."""

    joint_bound: float = Field(description="A joint reading beyond +-this means the arm is wound up or broken (rad).")
    joint_step: float = Field(0.15, description="Largest joint change per control step while unwinding (rad).")
    max_travel: float = Field(15.0, description="Largest joint travel an unwinding attempts; beyond it the arm is left alone (rad).")
    tolerance: float = Field(0.1, description="Joint error treated as back home after unwinding (rad).")
    settle: int = Field(5, description="Control steps held at the home joints before checking them.")


class JointSpec(_Section):
    origin_xyz: tuple[float, float, float] = Field(description="Joint origin in the parent link frame (m), as in the URDF.")
    origin_rpy: tuple[float, float, float] = Field(description="Joint origin rotation, roll-pitch-yaw (rad), as in the URDF.")
    axis: tuple[float, float, float] = Field(description="Rotation axis in the joint frame.")


class KinematicsSpec(_Section):
    """The arm's kinematic chain (base link to flange), for solving IK on the policy side and commanding joints.

    The device's own IK starts every step from many seeds and keeps the cheapest solution, which can sit a
    full turn away on a wrist joint; solving from the current joints keeps every step on the same branch.
    """

    base_yaw_deg: float = Field(description="Rotation of every arm's base link about world +z (deg).")
    joints: list[JointSpec] = Field(description="Revolute joints from the base link to the flange, in order.")
    joint_limit: float = Field( description="Solutions keep every joint within +-this (rad), inside recovery.joint_bound.")
    ik_iterations: int = Field(60, description="Damped least-squares iterations per solve.")
    ik_damping: float = Field(0.02, description="Damping of the least-squares step.")
    ik_rotation_weight: float = Field(0.2, description="Metres of position error one radian of orientation error counts as.")
    ik_tolerance: float = Field(0.0005, description="Position error at which a solve has converged (m).")
    ik_unreachable: float = Field(0.005, description="A solve still this far off is unreachable: the arm holds its joints (m).")
    check_tolerance: float = Field(0.003, description="FK of the observed joints must match the observed flange this well, "
                                   "or the episode falls back to the device's IK (m).")


class DeviceCard(_Section):
    name: str
    description: str
    control_hz: float
    action_type: str = Field(description="How poses are commanded, e.g. 'ee' (flange pose resolved by IK).")
    arms: dict[str, ArmSpec]
    gripper: GripperSpec
    reach: ReachSpec
    contact: ContactSpec
    workspace: Workspace
    perception: PerceptionSpec = Field(default_factory=PerceptionSpec)
    manipulation: ManipulationSpec = Field(default_factory=ManipulationSpec)
    recovery: RecoverySpec = Field(default_factory=RecoverySpec)
    cameras: dict[str, CameraSpec] = Field(default_factory=dict)
    table: TableSpec | None = None
    kinematics: KinematicsSpec | None = None
    sources: dict[str, str] = Field(default_factory=dict, description="Where each value comes from.")

    @classmethod
    def load(cls, path: str | Path) -> DeviceCard:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def builtin(cls, name: str) -> DeviceCard:
        text = resources.files("actbridge.devices").joinpath(f"{name}.yaml").read_text(encoding="utf-8")
        return cls.model_validate(yaml.safe_load(text))

    def dump(self, path: str | Path) -> None:
        data = self.model_dump(mode="json")
        Path(path).write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
