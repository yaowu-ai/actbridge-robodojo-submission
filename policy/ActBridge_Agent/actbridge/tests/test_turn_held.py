"""robo.turn_held on the kinematic dual X5: turning the wrist where the turn has IK, not necessarily on the spot."""

from __future__ import annotations

import numpy as np
import pytest

from actbridge.agent.bridge import StepBridge
from actbridge.agent.robo import Robo, RoboError
from agent_fake import CARD
from test_robo import BoxSegmenter, SceneDevice

CLOSE_IN = [0.22, -0.28, 0.916]  # 17 cm in front of the right mount: straight down reaches it, level does not from there


@pytest.fixture
def robo():
    device = SceneDevice(held=0.3)
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge, BoxSegmenter(device))
    robo.device = device
    yield robo
    bridge.close()


def test_a_turn_with_no_ik_on_the_spot_is_done_at_the_nearest_spot_that_has_it(robo):
    robo.move_to("right", CLOSE_IN, pitch=90, yaw=0)
    robo.set_gripper("right", 0)
    assert not robo.can_reach("right", CLOSE_IN, pitch=0, yaw=0)
    reply = robo.turn_held("right", pitch=0, yaw=0)
    assert reply["ok"] and reply["holding"] and 0 < reply["moved_m"] <= CARD.manipulation.turn_search_radius + 0.1
    state = robo.state()["right"]
    assert state["pitch"] == pytest.approx(0, abs=2) and state["yaw"] == pytest.approx(0, abs=2)
    np.testing.assert_allclose(state["tip"], reply["spot"], atol=CARD.reach.tolerance)
    assert robo.driver.commands["right"] < 0.5  # still holding: the moves kept the closed grip


def test_a_turn_that_works_on_the_spot_does_not_move_the_arm(robo):
    here = [0.25, -0.05, 0.95]
    robo.move_to("right", here, pitch=90, yaw=0)
    assert robo.can_reach("right", here, pitch=60, yaw=0)
    reply = robo.turn_held("right", pitch=60)
    assert reply["ok"] and reply["moved_m"] == pytest.approx(0, abs=1e-6)
    assert robo.state()["right"]["pitch"] == pytest.approx(60, abs=2)


def test_with_then_the_spot_also_lets_the_turned_wrist_reach_the_next_point(robo):
    robo.move_to("right", CLOSE_IN, pitch=90, yaw=0)
    then = [0.15, -0.1, 0.9]
    reply = robo.turn_held("right", pitch=0, yaw=0, then=then)
    assert reply["ok"] and reply["then_reachable"]
    assert robo.can_reach("right", then, pitch=0, yaw=0)


def test_when_no_spot_works_it_says_so_and_costs_no_step(robo, monkeypatch):
    robo.move_to("right", CLOSE_IN, pitch=90, yaw=0)
    steps = robo.device.steps
    monkeypatch.setattr(robo.card.manipulation, "turn_search_radius", 0.0)
    monkeypatch.setattr(robo.card.manipulation, "turn_search_heights", (0.0,))
    with pytest.raises(RoboError, match="no spot within"):
        robo.turn_held("right", pitch=0, yaw=0)
    assert robo.device.steps == steps
