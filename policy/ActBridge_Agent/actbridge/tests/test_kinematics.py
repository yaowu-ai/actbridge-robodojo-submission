from __future__ import annotations

import numpy as np
import pytest

from actbridge.device.card import DeviceCard
from actbridge.geometry import mat_to_quat, quat_to_mat
from actbridge.kinematics import TOP_DOWN_BAND_DEG, ArmKinematics, JointSpace, wrist_angles, wrist_rotation
from actbridge.primitives.base import ArmTarget

CARD = DeviceCard.builtin("robodojo_dual_x5")
# Joints and the flange RoboDojo reported in the same observation (joints_wound records, v2.2-full).
OBSERVED = [
    ('left', [0.172395, 2.272367, 3.950379, -1.647851, 0.206226, 0.272006], [-0.328816, -0.247401, 1.307649, -0.710452, -0.109817, -0.08585, -0.689802]),
    ('left', [-0.211713, 1.394394, 0.041439, 4.018388, -0.108684, -0.68964], [-0.303524, -0.45384, 0.942542, -0.357092, -0.47619, 0.794913, 0.117651]),
    ('left', [0.050037, 2.791744, 4.224279, -2.179438, 0.040453, 0.028539], [-0.314296, -0.133069, 1.140689, -0.658885, 0.260045, -0.255413, -0.658036]),
    ('right', [0.493533, 2.792809, 3.637862, -2.218292, 0.000407, -0.466872], [0.107151, -0.09068, 1.081332, -0.26009, 0.621303, -0.162602, -0.721038]),
    ('left', [-0.00203, 2.692297, 3.911479, -2.20789, -0.036415, -0.000418], [-0.299963, -0.107241, 1.148702, -0.611492, 0.329169, -0.341697, -0.63322]),
    ('left', [0.140228, 2.862359, 3.600403, -2.217949, 0.000464, 0.140259], [-0.359178, -0.028009, 1.048237, -0.518866, 0.473978, -0.479974, -0.525117]),
]


def _arm(name: str) -> ArmKinematics:
    return ArmKinematics(CARD.kinematics, CARD.arms[name].base)


def _pose(transform: np.ndarray) -> np.ndarray:
    return np.concatenate([transform[:3, 3], mat_to_quat(transform[:3, :3])])


@pytest.mark.parametrize("arm,joints,pose", OBSERVED)
def test_fk_gives_the_flange_robodojo_reports(arm, joints, pose):
    flange = _arm(arm).fk(np.array(joints))
    assert np.linalg.norm(flange[:3, 3] - pose[:3]) < 0.0005
    turn = flange[:3, :3].T @ quat_to_mat(np.array(pose[3:]))
    assert np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))) < 0.2


def test_the_start_pose_is_all_joints_zero_with_the_fingers_forward():
    flange = _arm("left").fk(np.zeros(6))
    np.testing.assert_allclose(flange[:3, 3], np.array(CARD.arms["left"].base) + [0.0005, 0.0977, 0.1565], atol=1e-3)
    np.testing.assert_allclose(flange[:3, 0], [0, 1, 0], atol=1e-3)  # fingers along world +y


def test_ik_from_a_nearby_seed_reaches_the_pose_on_the_same_branch():
    rng = np.random.default_rng(0)
    arm = _arm("right")
    for _ in range(50):
        truth = rng.uniform(-2.0, 2.0, 6)
        seed = truth + rng.uniform(-0.15, 0.15, 6)
        joints, miss = arm.ik(_pose(arm.fk(truth)), seed)
        assert miss < CARD.kinematics.ik_tolerance * 2
        # Not another branch (those are radians away); near the wrist singularity joints 4 and 6 trade off a little.
        assert np.abs(joints - truth).max() < 0.3


def test_a_path_of_small_flange_steps_gives_small_joint_steps():
    arm = _arm("left")
    joints = np.array([0.0, 0.8, 0.9, -0.6, 0.0, 0.0])
    start = arm.fk(joints)
    for i in range(1, 41):  # 20 cm sideways and down in 5 mm hops
        target = start.copy()
        target[:3, 3] += np.array([0.005, 0.0, -0.0025]) * i
        solved, miss = arm.ik(_pose(target), joints)
        assert miss < 0.001 and np.abs(solved - joints).max() < 0.1
        joints = solved


def test_an_unreachable_pose_is_reported_as_missed():
    arm = _arm("left")
    far = _pose(arm.fk(np.zeros(6)))
    far[:3] += [0.0, 1.5, 0.0]
    _, miss = arm.ik(far, np.zeros(6))
    assert miss > CARD.kinematics.ik_unreachable


class _Obs:
    arms = ("left", "right")

    def __init__(self, joints: dict[str, np.ndarray], offset: float = 0.0):
        self._joints = joints
        self._poses = {a: _pose(_arm(a).fk(j)) + [offset, 0, 0, 0, 0, 0, 0] for a, j in joints.items()}

    def pose(self, arm):
        return self._poses[arm].copy()

    def gripper(self, arm):
        return 1.0

    def joints(self, arm):
        return self._joints[arm]


START = {"left": np.array([0.1, 0.9, 1.0, -0.7, 0.1, 0.2]), "right": np.array([-0.1, 0.9, 1.0, -0.7, -0.1, -0.2])}


def test_pose_steps_become_joint_steps_for_both_arms():
    obs = _Obs(START)
    hold = {a: ArmTarget(obs.pose(a), 1.0) for a in obs.arms}
    target = obs.pose("right") + [0.0, 0.02, -0.01, 0, 0, 0, 0]
    steps = JointSpace(CARD).convert([{"right": ArmTarget(target, 0.0)}], hold, obs)
    assert set(steps[0]) == {"left", "right"} and all(t.joints is not None for t in steps[0].values())
    np.testing.assert_allclose(_arm("right").fk(steps[0]["right"].joints)[:3, 3], target[:3], atol=1e-3)
    np.testing.assert_allclose(steps[0]["left"].joints, START["left"], atol=1e-3)  # the idle arm holds
    assert steps[0]["right"].gripper == 0.0


def test_joints_that_disagree_with_the_observed_flange_turn_it_off_for_the_episode():
    logged = []
    space = JointSpace(CARD, lambda phase, **d: logged.append(phase))
    obs = _Obs(START, offset=0.02)
    hold = {a: ArmTarget(obs.pose(a), 1.0) for a in obs.arms}
    chunk = [{"right": ArmTarget(obs.pose("right"), 0.0)}]
    assert space.convert(chunk, hold, obs) == chunk and logged == ["joint_space_off"]
    assert space.convert(chunk, hold, _Obs(START)) == chunk  # stays off until reset
    space.reset()
    assert space.convert(chunk, hold, _Obs(START))[0]["right"].joints is not None


def test_a_wound_arm_leaves_the_call_in_flange_poses():
    wound = {**START, "left": START["left"] + [0, 0, 0, 5.0, 0, 0]}
    obs = _Obs(wound)
    hold = {a: ArmTarget(obs.pose(a), 1.0) for a in obs.arms}
    chunk = [{"right": ArmTarget(obs.pose("right"), 0.0)}]
    assert JointSpace(CARD).convert(chunk, hold, obs) == chunk


def _turned(rotation: np.ndarray, axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    angle = np.radians(degrees)
    return (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k) @ rotation


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0))))


def test_wrist_angles_invert_wrist_rotation_away_from_straight_down():
    home = np.eye(3)
    for pitch, yaw, roll in [(0, 0, 0), (30, -40, 20), (60, 120, -35), (-20, 170, 10), (80, -90, 45)]:
        got = wrist_angles(home, wrist_rotation(home, pitch, yaw, roll))
        assert np.allclose(got, (pitch, yaw, roll), atol=1e-6)


def test_a_nearly_top_down_wrist_reads_as_top_down_with_its_finger_yaw():
    # IK leaves a top-down wrist a fraction of a degree off; yaw and roll used to read noise (roll up to 180).
    home = np.eye(3)
    rng = np.random.default_rng(0)
    for _ in range(200):
        yaw = rng.uniform(-180, 180)
        wrist = _turned(wrist_rotation(home, 90, yaw, 0), rng.normal(size=3), 0.6)
        pitch, got_yaw, roll = wrist_angles(home, wrist)
        assert roll == 0.0 and abs(abs(pitch) - 90) < TOP_DOWN_BAND_DEG
        assert abs((got_yaw - yaw + 180) % 360 - 180) < 1.0
        assert _apart(wrist, wrist_rotation(home, pitch, got_yaw, roll)) < 1.5


def test_inside_the_top_down_band_the_angles_stay_close_to_the_rotation():
    home = np.eye(3)
    for pitch in (85.5, 87.0, 89.0):
        for yaw in (-150, 0, 70):
            for roll in (-45, 0, 30):
                wrist = wrist_rotation(home, pitch, yaw, roll)
                assert _apart(wrist, wrist_rotation(home, *wrist_angles(home, wrist))) < 4.0
