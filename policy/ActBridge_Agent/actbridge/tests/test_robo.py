"""actbridge.agent.robo on the kinematic dual X5, with a segmenter that knows where a box stands."""

from __future__ import annotations

import math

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
    robo.give_up()
    assert robo.finished
    with pytest.raises(RoboError):
        robo.wait(3)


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


def test_a_move_after_a_close_keeps_commanding_the_closed_grip(robo):
    robo.device.held = 0.6  # a wide object: the closed fingers read 0.6, above an open command's 0.5
    robo.move_to("right", [0.2, -0.05, CARD.table.z + 0.05], pitch=90, yaw=0)
    assert robo.set_gripper("right", robo.CLOSE)["holding"]
    moved = robo.move_to("right", [0.2, -0.05, CARD.table.z + 0.15])
    # Repeating the reading (0.6) as the command would open the fingers to it and drop the object.
    assert robo.driver.commands["right"] == robo.CLOSE and moved["holding"] and moved["gripper"] == pytest.approx(0.6)
    # `holding` is the gripper reading and nothing else: no wrist-view verdict, no notes.
    assert set(moved) == {"ok", "tip", "error_m", "pitch", "yaw", "roll", "clamped", "failure", "gripper", "holding"}
    assert robo.wait(3) and robo.state()["right"]["holding"]


def test_triangulate_finds_a_spot_from_two_views(robo):
    robo.move_to("left", [-0.2, -0.05, CARD.table.z + 0.15], pitch=90, yaw=0)
    spot = [-0.2, -0.02, CARD.table.z + 0.04]
    head, wrist = robo.project(spot, "cam_head"), robo.project(spot, "cam_left_wrist")
    found = robo.triangulate((head["row"], head["col"]), "cam_head", (wrist["row"], wrist["col"]), "cam_left_wrist")
    np.testing.assert_allclose(found["point"], spot, atol=0.003)
    assert found["gap_m"] < 0.003 and found["angle_deg"] > 10 and set(found) == {"point", "gap_m", "angle_deg"}
    off = robo.triangulate((head["row"], head["col"] + 40), "cam_head", (wrist["row"], wrist["col"]), "cam_left_wrist")
    assert off["gap_m"] > 5 * found["gap_m"] and "note" not in off  # the numbers are returned; no advice is attached
    with pytest.raises(RoboError, match="parallel"):
        robo.triangulate((head["row"], head["col"]), "cam_head", (head["row"], head["col"]), "cam_head")


def test_show_crop_enlarges_a_part_and_says_how_to_map_it_back(robo):
    reply = robo.show("cam_head", crop=(100, 200, 180, 300))
    label, image = robo.shown[-1]
    assert reply["origin"] == (100, 200) and reply["scale"] == pytest.approx(6.0)
    assert image.shape[:2] == (480, 600) and "enlarged x6" in label
    with pytest.raises(RoboError, match="crop"):
        robo.show("cam_head", crop=(10, 10, 12, 300))


def test_can_reach_matches_move_to_and_costs_no_step(robo):
    far = [0.12, -0.17, CARD.table.z + 0.05]
    assert not robo.can_reach("left", far, pitch=90, yaw=0) and robo.can_reach("left", far, pitch=45, yaw=0)
    assert robo.can_reach("left", [-0.2, 0.0, CARD.table.z + 0.1]) and robo.device.steps == 0


def test_a_gripper_change_is_held_a_fixed_number_of_steps_and_reports_only_the_reading(robo):
    robo.device.held = 0.33
    closed, steps = None, robo.driver.steps
    closed = robo.set_gripper("right", robo.CLOSE)
    assert set(closed) == {"gripper", "holding"} and closed["holding"]
    assert robo.driver.steps - steps == CARD.gripper.max_close_checks


def test_an_unreachable_wrist_is_refused_without_advice_and_nothing_is_adjusted(robo):
    goal = [0.12, -0.17, CARD.table.z + 0.05]  # far across, for the left arm: straight down does not reach
    with pytest.raises(RoboError, match="can't reach") as refused:
        robo.move_to("left", goal, pitch=90, yaw=0)
    assert "instead" not in str(refused.value) and robo.device.steps == 0
    assert robo.move_to("left", goal, pitch=45, yaw=0)["ok"]  # the wrist the caller asks for, exactly


def test_both_arms_go_home_in_the_same_steps(robo):
    robo.move_to("left", [-0.25, -0.05, CARD.table.z + 0.1], pitch=90, yaw=0)
    robo.move_to("right", [0.15, -0.1, CARD.table.z + 0.15], pitch=60, yaw=40)
    travel = max(float(np.abs(robo.device.joints[arm]).max()) for arm in ("left", "right"))
    before = robo.device.steps
    went = robo.home("both")
    assert went["left"]["ok"] and went["right"]["ok"]
    # One joint-space ramp for both arms, then the card's hold at home.
    assert robo.device.steps - before == math.ceil(travel / CARD.recovery.joint_step - 1e-9) + CARD.recovery.settle
    for arm in ("left", "right"):
        np.testing.assert_allclose(robo.device.joints[arm], 0.0, atol=CARD.recovery.tolerance)


class DemoDevice(JointDevice):
    """cam_head shows a gray level that rises 4 per step, as if something moved in view while the robot waits."""

    def obs(self):
        obs = super().obs()
        obs["vision"] = {"cam_head": {"color": np.full((480, 640, 3), min(4 * self.steps, 255), np.uint8)}}
        return obs


def test_a_frame_is_kept_after_every_step_of_a_wait_and_shown_again_by_number(monkeypatch):
    device = DemoDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge)
    try:
        assert robo.wait(20) == {"ok": True} and robo.driver.steps == 20
        assert robo.history() == list(range(21))
        assert abs(int(robo.image("cam_head", frame=10)[0, 0, 0]) - 40) <= 2
        robo.show("cam_head", frame=2)
        assert robo.shown[-1][0] == "cam_head frame 2"
        with pytest.raises(RoboError, match="no frame after frame 20"):
            robo.image("cam_head", frame=300)  # a frame not taken yet must not give the latest one
        with pytest.raises(RoboError, match="only cam_head"):
            robo.image("cam_left_wrist", frame=1)
        import actbridge.agent.robo as robo_module
        monkeypatch.setattr(robo_module, "HISTORY_LIMIT", 6)
        robo.wait(20)
        kept = robo.history()
        assert len(kept) <= 6 and kept[0] == 0 and kept[-1] == 40, kept  # the start and the latest stay
        assert abs(int(robo.image("cam_head", frame=40)[0, 0, 0]) - 160) <= 2  # numbers survive the thinning
    finally:
        bridge.close()


def test_what_was_tuned_on_benchmark_rollouts_is_gone(robo):
    """Committee review (2026-12-08): nothing developed from RoboDojo layout rollouts stays in the tool surface."""
    for gone in ("park", "reach_options", "plan_grip", "turn_held", "grip_views", "located"):
        assert not hasattr(robo, gone), gone
    for section, fields in (("perception", ("hold_check_rise", "hold_patch_diff", "hold_patch_unsure", "hold_turn_deg",
                                            "max_object_extent")),
                            ("manipulation", ("hold_hop_length", "move_settle_max", "park_forward", "free_turn_deg")),
                            ("gripper", ("width_per_reading", "min_settle_checks")),
                            ("kinematics", ("auto_adjust_pitch",))):
        for field in fields:
            assert not hasattr(getattr(CARD, section), field), field
    assert not hasattr(CARD, "lessons") and CARD.sources
