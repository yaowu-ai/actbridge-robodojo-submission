"""actbridge.agent.robo on the kinematic dual X5, with a segmenter that knows where a box stands."""

from __future__ import annotations

import re
import threading

import numpy as np
import pytest

from actbridge.agent.bridge import StepBridge
from actbridge.agent.robo import Robo, RoboError
from actbridge.perception.camera import camera_model
from actbridge.perception.segment import Mask
from actbridge.device.robodojo import RoboDojoObs
from agent_fake import CARD, JointDevice
from test_segment import box_mask

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
BOX = {"center": (0.12, 0.02), "size": (0.05, 0.05), "height": 0.05, "yaw_deg": 0.0}


class SceneDevice(JointDevice):
    """Each camera's image is a solid colour naming it, so the fake segmenter knows which view it got."""

    def obs(self):
        obs = super().obs()
        obs["vision"] = {name: {"color": np.full((480, 640, 3), 10 * (i + 1), np.uint8)} for i, name in enumerate(CAMERAS)}
        return obs


class BoxSegmenter:
    def __init__(self, device: SceneDevice):
        self.device = device

    def segment(self, image, prompt=None, point=None):
        camera = CAMERAS[int(image[0, 0, 0]) // 10 - 1]
        model = camera_model(CARD, camera, RoboDojoObs(self.device.obs()))
        try:
            mask = box_mask(model, **BOX)
        except Exception:
            return []
        return [mask] if prompt == "box" and mask.pixels else []


def _steps(robo, call):
    """The control steps `call` had the device play (replies carry no step count: the driver's own counter)."""
    before = robo.driver.steps
    call()
    return robo.driver.steps - before


@pytest.fixture
def robo():
    device = SceneDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge, BoxSegmenter(device))
    robo.device = device
    yield robo
    bridge.close()


def test_state_reads_the_start_pose_as_level_and_open(robo):
    state = robo.state()
    for arm in ("left", "right"):
        assert state[arm]["pitch"] == pytest.approx(0, abs=0.1) and state[arm]["yaw"] == pytest.approx(0, abs=0.1)
        assert state[arm]["gripper"] == 1.0 and not state[arm]["holding"]
    assert set(state) == {"left", "right"}


def test_move_to_reaches_the_point_with_the_wrist_down_and_reports_it(robo):
    goal = [0.2, -0.05, CARD.table.z + 0.12]
    moved = robo.move_to("right", goal, pitch=90, yaw=30)
    assert moved["ok"] and moved["error_m"] < CARD.reach.tolerance
    state = robo.state()["right"]
    np.testing.assert_allclose(state["tip"], goal, atol=CARD.reach.tolerance)
    assert state["pitch"] == pytest.approx(90, abs=1) and state["yaw"] == pytest.approx(30, abs=1)


def test_an_unreachable_target_costs_no_step(robo):
    with pytest.raises(RoboError, match="can't reach"):
        robo.move_to("left", [0.9, 0.6, CARD.table.z + 0.05])
    assert robo.device.steps == 0


def test_closing_on_nothing_is_not_holding_and_home_opens_it(robo):
    robo.move_to("left", [-0.2, 0.0, CARD.table.z + 0.1])
    assert not robo.set_gripper("left", 0.0)["holding"]
    went = robo.home("left")
    assert went["left"]["ok"] and robo.state()["left"]["gripper"] == 1.0
    np.testing.assert_allclose(robo.device.joints["left"], 0.0, atol=CARD.recovery.tolerance)


def test_locate_measures_the_box_from_the_views_that_see_it(robo):
    found = robo.locate("box")
    assert found["found"] and "cam_head" in found["views"]
    np.testing.assert_allclose(found["center_xyz"][:2], BOX["center"], atol=0.015)
    assert found["top_z"] == pytest.approx(CARD.table.z + BOX["height"], abs=0.015)
    assert not robo.locate("ghost")["found"]


def test_back_project_and_project_are_inverse(robo):
    point = [0.05, 0.1, CARD.table.z]
    pixel = robo.project(point)
    np.testing.assert_allclose(robo.back_project(pixel["row"], pixel["col"]), point, atol=0.002)


def test_give_up_stops_the_device(robo):
    robo.give_up(sure=True)
    with pytest.raises(RoboError):
        robo.wait(3)


def test_give_up_without_sure_only_asks_to_look_again_and_names_no_step_count(robo):
    with pytest.raises(RoboError, match="another way") as refused:
        robo.give_up()
    assert not any(ch.isdigit() for ch in str(refused.value))
    robo.wait(3)  # the episode goes on
    assert not robo.finished
    robo.give_up(sure=True)
    assert robo.finished


def test_robo_has_no_step_count_or_step_limit_to_read(robo):
    assert not hasattr(robo, "steps") and set(robo.state()) == {"left", "right"}
    texts = [robo.help()] + [robo.help(name) for name in dir(robo) if not name.startswith("_") and callable(getattr(robo, name))]
    for text in texts:
        assert not any(word in text.lower() for word in ("step_lim", "step limit", "step budget", "steps left", "steps are left"))


def test_angles_left_out_keep_their_value_and_the_start_image_stays(robo):
    robo.move_to("right", [0.2, -0.05, CARD.table.z + 0.15], pitch=90, yaw=40)
    moved = robo.move_to("right", [0.25, -0.1, CARD.table.z + 0.12])
    assert moved["pitch"] == pytest.approx(90, abs=1) and moved["yaw"] == pytest.approx(40, abs=1)
    tilted = robo.move_to("right", [0.25, -0.1, CARD.table.z + 0.12], pitch=60)
    assert tilted["pitch"] == pytest.approx(60, abs=1) and tilted["yaw"] == pytest.approx(40, abs=1)
    assert robo.image("cam_head", start=True).shape == (480, 640, 3)


class PaintedDevice(JointDevice):
    """Every camera sees a red box (BOX) on a gray table, rendered from the arms' current poses."""

    def obs(self):
        obs = super().obs()
        state = RoboDojoObs(obs)
        vision = {}
        for name in CAMERAS:
            image = np.full((480, 640, 3), 120, np.uint8)
            image[box_mask(camera_model(CARD, name, state), **BOX).mask] = (200, 30, 30)
            vision[name] = {"color": image}
        obs["vision"] = vision
        return obs


@pytest.fixture
def painted():
    from actbridge.perception.segment import ColorSegmenter

    device = PaintedDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge, ColorSegmenter())
    yield robo
    bridge.close()


def test_without_a_model_a_pointed_box_is_measured_and_phrases_are_refused(painted):
    with pytest.raises(RoboError, match="point="):
        painted.locate("box")
    pixel = painted.project([*BOX["center"], CARD.table.z + BOX["height"]])
    one = painted.locate(point=(pixel["row"], pixel["col"]))
    assert one["found"], one
    np.testing.assert_allclose(one["center_xyz"][:2], BOX["center"], atol=0.02)
    # A wrist camera above the box gives the second view, seeded from the head's rough position.
    painted.move_to("right", [0.16, -0.10, CARD.table.z + 0.25], pitch=60, yaw=20)
    two = painted.locate(point=(pixel["row"], pixel["col"]))
    assert two["method"] == "visual hull" and "cam_right_wrist" in two["views"], two
    assert two["top_z"] == pytest.approx(CARD.table.z + BOX["height"], abs=0.012)
    np.testing.assert_allclose(two["center_xyz"][:2], BOX["center"], atol=0.012)
    assert not painted.locate(point=(5, 5))["found"]  # the table is no object


def test_a_gripper_change_ends_once_the_fingers_stop_and_reports_the_gap(robo):
    robo.device.held = 0.33  # closes on something 3.3 cm across
    before = robo.driver.steps
    closed = robo.set_gripper("right", robo.CLOSE)
    assert closed["holding"] and closed["width_m"] == pytest.approx(0.033, abs=0.002)
    assert "steps" not in closed
    assert robo.driver.steps - before == CARD.gripper.min_settle_checks < CARD.gripper.max_close_checks + 1
    assert "width_m" not in robo.set_gripper("right", robo.OPEN)


def test_a_move_after_a_close_keeps_commanding_the_closed_grip(robo):
    robo.device.held = 0.6  # a wide object: the closed fingers read 0.6, above an open command's 0.5
    robo.move_to("right", [0.2, -0.05, CARD.table.z + 0.05], pitch=90, yaw=0)
    assert robo.set_gripper("right", robo.CLOSE)["holding"]
    moved = robo.move_to("right", [0.2, -0.05, CARD.table.z + 0.15])
    # Repeating the reading (0.6) as the command would open the fingers to it and drop the object.
    assert robo.driver.commands["right"] == robo.CLOSE and moved["holding"] and moved["gripper"] == pytest.approx(0.6)
    assert robo.wait(3) and robo.state()["right"]["holding"]


def test_an_unreachable_wrist_close_to_a_reachable_one_is_adjusted_and_others_are_refused(robo):
    goal = [0.12, -0.17, CARD.table.z + 0.05]  # far across, for the left arm: straight down does not reach
    moved = robo.move_to("left", goal, pitch=90, yaw=0)
    assert moved["ok"] and moved["adjusted"].endswith("(pitch 90, yaw 0 can't reach)"), moved
    assert moved["pitch"] == pytest.approx(float(re.match(r"pitch ([\d.]+)", moved["adjusted"])[1]), abs=1)
    assert "adjusted" not in robo.move_to("left", [-0.2, 0.0, CARD.table.z + 0.1], pitch=90, yaw=0)


def test_with_no_adjusting_an_unreachable_wrist_names_ones_that_reach():
    card = CARD.model_copy(update={"kinematics": CARD.kinematics.model_copy(update={"auto_adjust_pitch": 0.0})})
    device = SceneDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(card, bridge, BoxSegmenter(device))
    try:
        with pytest.raises(RoboError, match="reachable instead: .*pitch") as refused:
            robo.move_to("left", [0.12, -0.17, CARD.table.z + 0.05], pitch=90, yaw=0)
        assert device.steps == 0
        option = re.search(r"reachable instead: (\w+) arm with pitch ([\d.]+), yaw (-?[\d.]+)", str(refused.value))
        arm, pitch, yaw = option[1], float(option[2]), float(option[3])
        assert robo.move_to(arm, [0.12, -0.17, CARD.table.z + 0.05], pitch=pitch, yaw=yaw)["ok"]
    finally:
        bridge.close()


def test_both_arms_go_home_in_the_same_steps(robo):
    import math

    robo.move_to("left", [-0.25, 0.05, CARD.table.z + 0.1], pitch=90, yaw=0)
    robo.move_to("right", [0.15, -0.1, CARD.table.z + 0.15], pitch=60, yaw=40)
    travel = max(float(np.abs(robo.device.joints[arm]).max()) for arm in ("left", "right"))
    before = robo.device.steps
    went = robo.home("both")
    assert went["left"]["ok"] and went["right"]["ok"]
    # One joint-space ramp for both arms, and no hold at home once the joints are there.
    assert "steps" not in went["left"] and robo.device.steps - before == math.ceil(travel / CARD.recovery.joint_step - 1e-9)
    for arm in ("left", "right"):
        np.testing.assert_allclose(robo.device.joints[arm], 0.0, atol=CARD.recovery.settle_tolerance)


class LaggingDevice(SceneDevice):
    """The joints only go 30% of the way to each command per step, as RoboDojo's joint controller lags on long moves."""

    def apply(self, action):
        before = {arm: self.joints[arm].copy() for arm in self.joints}
        super().apply(action)
        for arm in self.joints:
            self.joints[arm] = before[arm] + 0.3 * (self.joints[arm] - before[arm])


def test_a_lagging_move_settles_at_its_goal_and_a_skill_move_does_not():
    from actbridge.primitives.motion import MoveTip

    device = LaggingDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge, BoxSegmenter(device))
    goal = [0.25, -0.12, CARD.table.z + 0.12]
    reply = robo.move_to("right", goal, pitch=90, yaw=0)  # from the level start pose: long, and the wrist turns
    assert reply["ok"] and reply["error_m"] < CARD.manipulation.move_settle_error + 1e-3, reply
    assert robo.card.manipulation.move_settle_max > 0
    from actbridge.geometry import mat_to_quat
    from actbridge.kinematics import wrist_rotation

    quat = mat_to_quat(wrist_rotation(robo.home_rotation["right"], 90, 0, 0))
    errors = {}
    for settle_max in (0, CARD.manipulation.move_settle_max):  # the same move from the start pose
        robo.home("right")
        driven = robo.driver.run(MoveTip("right", np.array(goal), quat, settle_max=settle_max))
        errors[settle_max] = driven.result.data["error_m"]
    assert errors[0] > CARD.manipulation.move_settle_error, errors  # the fake lags as RoboDojo does
    assert errors[CARD.manipulation.move_settle_max] <= CARD.manipulation.move_settle_error, errors  # settled until close
    bridge.close()


def test_a_region_as_big_as_the_table_is_not_an_object():
    device = SceneDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)

    class TableSegmenter(BoxSegmenter):
        def segment(self, image, prompt=None, point=None):
            camera = CAMERAS[int(image[0, 0, 0]) // 10 - 1]
            model = camera_model(CARD, camera, RoboDojoObs(self.device.obs()))
            try:
                mask = box_mask(model, center=(0.0, -0.05), size=(1.2, 0.8), height=0.002, yaw_deg=0.0)
            except Exception:
                return []
            return [mask] if mask.pixels else []

    robo = Robo(CARD, bridge, TableSegmenter(device))
    found = robo.locate("box")
    assert not found["found"] and "table or the background" in found["error"], found
    bridge.close()


def test_triangulate_finds_a_spot_from_two_views(robo):
    robo.move_to("left", [-0.2, -0.05, CARD.table.z + 0.15], pitch=90, yaw=0)
    spot = [-0.2, -0.02, CARD.table.z + 0.04]
    head, wrist = robo.project(spot, "cam_head"), robo.project(spot, "cam_left_wrist")
    found = robo.triangulate((head["row"], head["col"]), "cam_head", (wrist["row"], wrist["col"]), "cam_left_wrist")
    np.testing.assert_allclose(found["point"], spot, atol=0.003)
    assert found["gap_m"] < 0.003 and found["angle_deg"] > 10 and "note" not in found
    off = robo.triangulate((head["row"], head["col"] + 40), "cam_head", (wrist["row"], wrist["col"]), "cam_left_wrist")
    assert "not the same spot" in off["note"], off
    with pytest.raises(RoboError, match="parallel"):
        robo.triangulate((head["row"], head["col"]), "cam_head", (head["row"], head["col"]), "cam_head")


def test_show_crop_enlarges_a_part_and_says_how_to_map_it_back(robo):
    reply = robo.show("cam_head", crop=(100, 200, 180, 300))
    label, image = robo.shown[-1]
    assert reply["origin"] == (100, 200) and reply["scale"] == pytest.approx(6.0)
    assert image.shape[:2] == (480, 600) and "enlarged x6" in label
    with pytest.raises(RoboError, match="crop"):
        robo.show("cam_head", crop=(10, 10, 12, 300))


class CarryDevice(PaintedDevice):
    """PaintedDevice whose box rides with the right fingertips (up, and sideways once off the table) after they close
    on it (`carry`), or stays put."""

    def __init__(self, carry: bool, box: dict, **kwargs):
        super().__init__(**kwargs)
        self.carry, self.box, self.closed_at = carry, box, None

    def obs(self):
        obs = JointDevice.obs(self)
        state = RoboDojoObs(obs)
        flange = state.pose("right")[:3]
        if self.grip["right"] < 0.5 and self.closed_at is None:
            self.closed_at = flange.copy()
        moved = np.zeros(3)
        if self.carry and self.closed_at is not None:
            moved = flange - self.closed_at
            moved[2] = max(moved[2], 0.0)
        vision = {}
        for name in CAMERAS:
            model = camera_model(CARD, name, state)
            shifted = type("Lowered", (), {"height": model.height, "width": model.width, "intrinsic": model.intrinsic,
                                           "camera_to_world": model.camera_to_world,
                                           "origin": model.origin - moved})()
            image = np.full((480, 640, 3), 120, np.uint8)
            image[box_mask(shifted, **self.box).mask] = (200, 30, 30)
            vision[name] = {"color": image}
        obs["vision"] = vision
        return obs


@pytest.mark.parametrize("carry", [True, False])
def test_after_a_lift_the_wrist_view_tells_a_held_box_from_one_left_on_the_table(carry):
    from actbridge.perception.segment import ColorSegmenter

    x, y = BOX["center"][0] + 0.12, BOX["center"][1] - 0.1  # within the right arm's top-down reach
    device = CarryDevice(carry, {**BOX, "center": (x, y)}, held=0.4)  # the reading says closed on something either way
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge, ColorSegmenter())
    try:
        grip_z = CARD.table.z + BOX["height"] / 2
        robo.move_to("right", [x, y, grip_z + 0.10], pitch=90, yaw=0)
        robo.move_to("right", [x, y, grip_z])
        closed = robo.set_gripper("right", robo.CLOSE)
        assert closed["holding"]  # before a lift only the reading can tell
        low = robo.move_to("right", [x, y, grip_z + 0.03])
        assert low["hold_check"] == "gripper reading" and low["holding"]
        lifted = robo.move_to("right", [x, y, grip_z + 0.12])
        assert lifted["hold_check"] == "wrist view" and lifted["holding"] is carry, lifted
        assert robo.state()["right"]["holding"] is carry
    finally:
        bridge.close()


def test_a_wrist_view_change_between_the_two_thresholds_leaves_the_call_to_the_reading(monkeypatch):
    x, y = BOX["center"][0] + 0.12, BOX["center"][1] - 0.1
    device = CarryDevice(False, {**BOX, "center": (x, y)}, held=0.4)
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge, None)
    try:
        grip_z = CARD.table.z + BOX["height"] / 2
        robo.move_to("right", [x, y, grip_z + 0.10], pitch=90, yaw=0)
        robo.move_to("right", [x, y, grip_z])
        robo.set_gripper("right", robo.CLOSE)
        lifted = robo.move_to("right", [x, y, grip_z + 0.12])
        assert lifted["hold_check"] == "wrist view" and lifted["holding"] is False
        change = lifted["hold_change"]
        perception = CARD.perception.model_copy(update={"hold_patch_diff": change - 1, "hold_patch_unsure": change + 1})
        monkeypatch.setattr(robo, "card", CARD.model_copy(update={"perception": perception}))
        again = robo.move_to("right", [x, y, grip_z + 0.12])
        assert again["hold_check"].startswith("wrist view unsure") and again["holding"] is True, again
    finally:
        bridge.close()


def _carry_robo(carry: bool, held: float):
    x, y = BOX["center"][0] + 0.12, BOX["center"][1] - 0.1
    device = CarryDevice(carry, {**BOX, "center": (x, y)}, held=held)
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge, None)
    grip_z = CARD.table.z + BOX["height"] / 2
    robo.move_to("right", [x, y, grip_z + 0.10], pitch=90, yaw=0)
    robo.move_to("right", [x, y, grip_z])
    closed = robo.set_gripper("right", robo.CLOSE)
    return robo, bridge, (x, y, grip_z), closed


def test_a_turn_while_holding_takes_the_wrist_view_again_and_the_reading_decides_until_the_next_rise():
    robo, bridge, (x, y, z), _ = _carry_robo(True, 0.4)
    try:
        lifted = robo.move_to("right", [x, y, z + 0.12])
        assert lifted["hold_check"] == "wrist view" and lifted["holding"]
        turned = robo.move_to("right", [x, y, z + 0.12], yaw=60)
        assert turned["hold_check"] == "gripper reading" and turned["holding"], turned
        assert robo.grip_views["right"].z == pytest.approx(turned["tip"][2], abs=0.01)
        higher = robo.move_to("right", [x, y, z + 0.20])
        assert higher["hold_check"] == "wrist view" and higher["holding"], higher
    finally:
        bridge.close()


def test_a_wrist_view_against_the_reading_is_flagged_and_robo_keeps_the_grip_closed():
    robo, bridge, (x, y, z), _ = _carry_robo(False, 0.4)  # the reading says closed on something, the view disagrees
    try:
        lifted = robo.move_to("right", [x, y, z + 0.12])
        assert lifted["hold_check"] == "wrist view" and lifted["holding"] is False
        assert "still read" in lifted["hold_note"]
        home = robo.home("right")["right"]
        assert "kept_closed" in home and robo.driver.commands["right"] < 0.5
        assert robo.home("right", open_gripper=True)["right"].get("kept_closed") is None
        assert robo.driver.commands["right"] == CARD.gripper.open
    finally:
        bridge.close()


class DemoDevice(JointDevice):
    """cam_head shows a gray level that rises 4 per step, as if something moved in view while the robot waits."""

    def obs(self):
        obs = super().obs()
        obs["vision"] = {"cam_head": {"color": np.full((480, 640, 3), min(4 * self.steps, 255), np.uint8)}}
        return obs


def test_frames_are_kept_during_waits_and_shown_again_by_number(monkeypatch):
    device = DemoDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge)
    try:
        assert robo.wait(20) == {"ok": True} and robo.driver.steps == 20
        assert robo.history() == [0, 1, 2, 3, 4]  # frame numbers in order, not step counts
        assert abs(int(robo.image("cam_head", frame=2)[0, 0, 0]) - 40) <= 2  # the frame kept at step 10
        assert abs(int(robo.image("cam_head", frame=0)[0, 0, 0]) - 0) <= 2
        robo.show("cam_head", frame=2)
        assert robo.shown[-1][0] == "cam_head frame 2"
        with pytest.raises(RoboError, match="no frame after frame 4"):
            robo.image("cam_head", frame=300)  # a frame not taken yet must not give the latest one
        with pytest.raises(RoboError, match="only cam_head"):
            robo.image("cam_left_wrist", frame=1)
        import actbridge.agent.robo as robo_module
        monkeypatch.setattr(robo_module, "HISTORY_LIMIT", 6)
        robo.wait(20)
        kept = robo.history()
        assert len(kept) <= 6 and kept[0] == 0 and kept[-1] == 8, kept  # the start and the latest stay
        assert abs(int(robo.image("cam_head", frame=8)[0, 0, 0]) - 160) <= 2  # numbers survive the thinning
    finally:
        bridge.close()


def test_a_re_measurement_far_from_the_previous_one_is_flagged(robo):
    first = robo.locate("box")
    assert first["found"] and "shift_m" not in first
    again = robo.locate("box")
    assert "shift_m" not in again  # the same reading again
    robo.located[-1] = ("box", np.asarray(first["center_xyz"]) + [0.04, 0.0, 0.0])  # as if the last reading was 4 cm off
    third = robo.locate("box")
    assert third["shift_m"] == pytest.approx(0.04, abs=1e-3) and "look at the images" in third["note"], third


def test_a_move_with_the_gripper_closed_carries_in_the_cards_shorter_hops():
    from actbridge.perception.segment import ColorSegmenter

    x, y = BOX["center"][0] + 0.12, BOX["center"][1] - 0.1
    steps = {}
    for close in (False, True):
        bridge = StepBridge(poll_s=1.0)
        CarryDevice(True, {**BOX, "center": (x, y)}, held=0.4).start(bridge)
        robo = Robo(CARD, bridge, ColorSegmenter())
        try:
            grip_z = CARD.table.z + BOX["height"] / 2
            robo.move_to("right", [x, y, grip_z + 0.10], pitch=90, yaw=0)
            robo.set_gripper("right", robo.CLOSE if close else robo.OPEN)
            steps[close] = _steps(robo, lambda: robo.move_to("right", [x - 0.12, y, grip_z + 0.10]))
        finally:
            bridge.close()
    assert CARD.manipulation.hold_hop_length < CARD.manipulation.hop_length
    assert steps[True] > steps[False], steps


def test_can_reach_matches_move_to_and_costs_no_step(robo):
    far = [0.12, -0.17, CARD.table.z + 0.05]
    assert not robo.can_reach("left", far, pitch=90, yaw=0) and robo.can_reach("left", far, pitch=45, yaw=0)
    assert robo.can_reach("left", [-0.2, 0.0, CARD.table.z + 0.1]) and robo.device.steps == 0


def test_a_descent_stopped_above_its_goal_says_where_the_fingertips_rest(robo):
    z = CARD.table.z
    note = robo._stopped_note("unreached", {"tip": [0.1, 0.0, z + 0.075], "goal": [0.1, 0.002, z + 0.01]})
    assert "came to rest at z" in note["stopped"] and "6.5 cm above" in note["stopped"]
    sideways = robo._stopped_note("unreached", {"tip": [0.1, 0.0, z + 0.1], "goal": [0.2, 0.0, z + 0.1]})
    assert "short of the goal" in sideways["stopped"]
    assert robo._stopped_note(None, {"tip": [0, 0, 0], "goal": [0, 0, 0]}) == {}


def test_park_puts_the_fingers_down_in_front_of_the_mount_and_the_next_grasp_turns_less(robo):
    target = [0.25, -0.05, CARD.table.z + 0.12]
    robo.move_to("right", target, pitch=90, yaw=0)
    parked = robo.park("right")["right"]
    assert parked["ok"] and parked["pitch"] == pytest.approx(90, abs=2)
    assert parked["tip"][1] == pytest.approx(CARD.arms["right"].base[1] + CARD.manipulation.park_forward, abs=0.01)
    from_park = _steps(robo, lambda: robo.move_to("right", target, pitch=90, yaw=0))
    robo.home("right")
    from_home = _steps(robo, lambda: robo.move_to("right", target, pitch=90, yaw=0))
    assert from_park < from_home


def test_an_open_gripper_turns_faster_than_a_closed_one(robo, monkeypatch):
    manipulation = CARD.manipulation.model_copy(update={"free_turn_deg": 20.0})
    monkeypatch.setattr(robo, "card", CARD.model_copy(update={"manipulation": manipulation}))
    target = [0.25, -0.2, CARD.table.z + 0.2]
    turn = _steps(robo, lambda: robo.move_to("right", target, pitch=90, yaw=0))  # 90 deg from the start pose, open
    robo.home("right")
    robo.set_gripper("right", robo.CLOSE)
    closed = _steps(robo, lambda: robo.move_to("right", target, pitch=90, yaw=0))
    assert turn < closed


def test_reach_options_lists_the_wrists_can_reach_accepts_and_costs_no_step(robo):
    tip = [0.3, -0.1, CARD.table.z + 0.05]
    options = robo.reach_options(tip, yaw=0)
    assert options and all(robo.can_reach(o["arm"], tip, o["pitch"], o["yaw"]) for o in options)
    assert {o["yaw"] for o in options} <= {0.0, -180.0}
    assert robo.reach_options(tip, pitch=90, arm="right")
    assert robo.device.steps == 0


def test_plan_grip_finds_an_arm_that_reaches_pick_and_place_with_the_turn():
    device = SceneDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge)
    try:
        z = CARD.table.z + 0.03
        plan = robo.plan_grip([0.25, -0.1, z], [0.15, -0.05, z], grasp_yaw=30, turn=90)
        assert plan["options"]
        for o in plan["options"]:
            assert o["grip_yaw"] in (30.0, -150.0) and o["place_yaw"] == pytest.approx(((o["grip_yaw"] + 270) % 360) - 180)
            assert robo.can_reach(o["arm"], [0.15, -0.05, z], o["place_pitch"], o["place_yaw"])
        far = robo.plan_grip([0.55, 0.3, z], [-0.55, 0.3, z], grasp_yaw=0)
        assert not far["options"] and "handover" not in far["note"] and "other arm" in far["note"]
        assert device.steps == 0
    finally:
        bridge.close()


def test_park_falls_back_to_a_nearby_spot_or_home_when_its_pose_is_out_of_reach(robo, monkeypatch):
    manipulation = CARD.manipulation.model_copy(update={"park_forward": 0.9})  # far beyond reach
    monkeypatch.setattr(robo, "card", CARD.model_copy(update={"manipulation": manipulation}))
    robo.move_to("right", [0.25, -0.05, CARD.table.z + 0.12], pitch=90, yaw=0)
    parked = robo.park("right")["right"]
    assert parked["ok"] and "went home" in parked["note"]
