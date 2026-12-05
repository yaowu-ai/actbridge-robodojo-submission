"""DeviceCard: everything learned about how a device actually behaves.

The card is the device-level artifact actbridge produces. Primitives read their
constants only from here, so the trainer can improve a device by patching its
YAML without touching code, and another model can read the card to understand
the device. `lessons` records why a value differs from the vendor spec.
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
    settled_delta: float = Field(description="Reading change between checks below which closing has finished.")
    max_close_checks: int = Field(description="Give up waiting for the fingers to settle after this many checks.")
    width_per_reading: float = Field(0.10, description="Gap between the closed fingers per unit of the gripper reading (m): "
                                                       "the width of what they hold.")
    min_settle_checks: int = Field(2, description="Steps a gripper change is held at least before its reading counts as settled.")


class ReachSpec(_Section):
    max_reach: float = Field(description="Flange distance from the mount beyond which top-down IK fails (m).")
    min_reach: float = Field(description="Smallest reach radius retries may shrink to (m).")
    tolerance: float = Field(description="Pose error treated as 'reached' (m).")
    max_retries: int = Field(description="Reach-shrinking retries before accepting a shortfall.")
    retry_step: float = Field(description="Reach radius reduction per retry (m).")
    top_down_horizontal: float | None = Field(
        None, description="Horizontal distance from the mount beyond which a top-down wrist cannot get down to a "
        "tabletop point (m); None = not measured."
    )
    grasp_tilts: list[float] = Field(
        default_factory=list, description="Outward finger tilts (deg, smallest first) a grasp may use when the wrist "
        "cannot reach straight down; the smallest that brings the flange within top_down_horizontal is used."
    )
    descend_miss: float | None = Field(
        None, description="A grasp descent ending this far from its target horizontally did not get there (out of "
        "reach or blocked); the grasp backs off without closing (m). None = always close."
    )


class ContactSpec(_Section):
    stall: float = Field(description="Arm stopped this far above its target means it is touching something (m).")
    backoff: float = Field(description="Height above the contact point to close the fingers at (m).")
    table_clearance: float = Field(description="Never command fingertips closer than this to the support plane (m).")


class GraspSpec(_Section):
    min_depth: float = Field(description="Minimum fingertip depth below the object's top (m).")
    max_depth: float = Field(description="Maximum fingertip depth below the object's top (finger length limit, m).")
    pregrasp_height: float = Field(description="Approach height above the grasp pose (m).")
    lift_clearance: float = Field(description="Straight-up distance before moving sideways while holding (m).")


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
    max_ray_gap: float = Field(0.03, description="Pointed rays farther apart than this at their closest point are treated as different spots (m).")
    min_ray_angle_deg: float = Field(5.0, description="Views closer than this angle are too parallel to triangulate (deg).")
    below_table_tolerance: float = Field(0.03, description="Triangulated points up to this far below the table are clamped onto it, not rejected (m).")
    max_refine_shift: float = Field(0.05, description="A close-up re-aim moving the target farther than this is distrusted and ignored (m).")
    default_top_height: float = Field(0.04, description="Object-top height above the table when no estimate exists (m).")
    sweep_max_height: float = Field(0.30, description="Highest object top a mask measurement sweeps planes up to (m above the table).")
    sweep_step: float = Field(0.002, description="Spacing of the horizontal planes a mask measurement sweeps (m).")
    footprint_cell: float = Field(0.004, description="Grid cell masks are rasterized into on a plane when views are compared (m).")
    min_mask_pixels: int = Field(30, description="A segmentation mask with fewer pixels than this counts as not found.")
    min_view_agreement: float = Field(0.2, description="Views whose masks' hull cross-section is smaller than this share of one mask's "
                                                      "table footprint are not of the same object; the measurement keeps one view.")
    max_view_color_gap: float = Field(40.0, description="A region found in another view for a pointed object is the same object "
                                                         "only if its mean colour is within this RGB distance of the first view's.")
    max_object_extent: float = Field(0.60, description="A measured region longer than this is the table or the background, "
                                                       "not an object, and `locate` reports it not found (m).")
    show_zoom_max: float = Field(6.0, description="robo.show(crop=...) enlarges a crop at most this many times (and to at most "
                                                  "the camera's own image size).")
    hold_check_rise: float = Field(0.06, description="Once a closed gripper's fingertips are this far above where they closed, "
                                                     "`holding` is judged from the wrist camera (m).")
    hold_patch_half: int = Field(70, description="Half the side of the wrist-image square around the fingertips compared for "
                                                 "the hold check (px).")
    hold_patch_diff: float = Field(50.0, description="Largest mean absolute RGB change of that square between the close and now "
                                                     "for the object to count as held: a held object rises with the camera.")
    hold_patch_unsure: float = Field(65.0, description="Up to this change (above hold_patch_diff) the wrist view cannot tell, "
                                                       "and the gripper reading decides.")
    hold_turn_deg: float = Field(15.0, description="A move with the gripper closed that turns the wrist more than this from where the "
                                                   "wrist view was taken, or that something stops, takes that view again: the wrist "
                                                   "camera then sees the scene from elsewhere, so the reading decides until the "
                                                   "fingertips rise `hold_check_rise` above it (deg).")
    hull_keep: float = Field(0.85, description="An object's top is the highest plane whose hull cross-section keeps this share of the largest.")


class ManipulationSpec(_Section):
    """Placing, pressing and pushing. Defaults are untrained first guesses; the trainer may tune them."""

    approach_height: float = Field(0.10, description="Fingertip height above a target before the final straight descent (m).")
    place_release_height: float = Field(0.03, description="Fingertip height above the target surface where a held object is let go (m).")
    hop_length: float = Field(0.03, description="Longest straight hop per control step on long moves (m).")
    hold_hop_length: float | None = Field(None, description="Longest hop per control step of a free move whose gripper is "
                                          "commanded closed, i.e. while carrying, in the code agent's moves (m; None: hop_length).")
    max_turn_deg: float = Field(10.0, description="Largest wrist rotation per control step on free moves (deg).")
    free_turn_deg: float | None = Field(None, description="Largest wrist rotation per control step of a code-agent move whose "
                                        "gripper is commanded open, i.e. nothing to shake out (deg; None: max_turn_deg).")
    park_forward: float = Field(0.25, description="robo.park's fingertips this far in front of the arm's mount (m).")
    park_height: float = Field(0.15, description="robo.park's fingertips this high above the table (m).")
    move_settle_max: int = Field(0, description="Extra hold steps a code-agent move may take at its goal while the fingertips "
                                                 "still close in on it (0: one step, as the skills' moves).")
    move_settle_error: float = Field(0.005, description="A move settles until its fingertips are this close to the goal (m).")
    move_settle_progress: float = Field(0.001, description="A settling move stops once a step brings the fingertips less than "
                                                           "this much closer (contact holds them, m).")
    turn_search_radius: float = Field(0.25, description="robo.turn_held searches spots up to this far from the fingertips horizontally (m).")
    turn_search_step: float = Field(0.04, description="Grid spacing of robo.turn_held's search (m).")
    turn_search_heights: tuple[float, ...] = Field((0.0, 0.05, -0.05, 0.10), description="Heights above the fingertips' "
                                                   "current one that robo.turn_held tries (m).")
    turn_search_max: int = Field(200, description="Nearest spots robo.turn_held checks at most (each costs a few IK solves).")
    turn_clearance: float = Field(0.10, description="Lowest fingertip height above the table robo.turn_held turns at, so "
                                  "what hangs below the fingers clears the table (m).")


class RecoverySpec(_Section):
    """Bringing an arm back whose joints went somewhere the flange-pose control can't recover from."""

    joint_bound: float = Field(3.45, description="A joint reading beyond +-this means the arm is wound up or broken (rad).")
    joint_step: float = Field(0.15, description="Largest joint change per control step while unwinding (rad).")
    max_travel: float = Field(15.0, description="Largest joint travel an unwinding attempts; beyond it the arm is left alone (rad).")
    tolerance: float = Field(0.1, description="Joint error treated as back home after unwinding (rad).")
    settle: int = Field(5, description="Control steps held at the home joints before checking them.")
    settle_tolerance: float = Field(0.02, description="With an early-ending settle (robo.home), holding at home stops once every moving joint is within this (rad).")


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
    joint_limit: float = Field(3.1, description="Solutions keep every joint within +-this (rad), inside recovery.joint_bound.")
    ik_iterations: int = Field(60, description="Damped least-squares iterations per solve.")
    ik_damping: float = Field(0.02, description="Damping of the least-squares step.")
    ik_rotation_weight: float = Field(0.2, description="Metres of position error one radian of orientation error counts as.")
    ik_tolerance: float = Field(0.0005, description="Position error at which a solve has converged (m).")
    ik_unreachable: float = Field(0.005, description="A solve still this far off is unreachable: the arm holds its joints (m).")
    auto_adjust_pitch: float = Field(15.0, description="robo.move_to takes the same arm's nearest reachable wrist itself when it is within this much pitch of an unreachable one (deg); 0 never.")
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
    grasp: GraspSpec
    workspace: Workspace
    perception: PerceptionSpec
    manipulation: ManipulationSpec = Field(default_factory=ManipulationSpec)
    recovery: RecoverySpec = Field(default_factory=RecoverySpec)
    cameras: dict[str, CameraSpec] = Field(default_factory=dict)
    table: TableSpec | None = None
    kinematics: KinematicsSpec | None = None
    lessons: dict[str, str] = Field(default_factory=dict, description="Why learned values differ from the spec.")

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
