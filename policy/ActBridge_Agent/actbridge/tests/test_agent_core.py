"""The code-as-action agent's plumbing: the step bridge, the primitive driver and the cell sandbox."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from actbridge.agent.bridge import WAIT, EpisodeOver, StepBridge
from actbridge.agent.driver import Driver
from actbridge.agent.sandbox import Sandbox, audit
from actbridge.primitives.motion import MoveTip, fingertip
from agent_fake import CARD, JointDevice

TOP_DOWN = np.array([0.70710678, 0.0, 0.70710678, 0.0])  # [w, x, y, z]: flange +x (the fingers) pointing down


def test_get_action_waits_while_the_agent_thinks_and_hands_out_what_it_posts():
    bridge = StepBridge(poll_s=0.05)
    bridge.update_obs({"n": 0})
    assert bridge.get_action() == WAIT
    got: list = []
    agent = threading.Thread(target=lambda: got.append(bridge.run([{"a": 1}, {"a": 2}])))
    agent.start()
    assert bridge.get_action() == [{"a": 1}, {"a": 2}]
    bridge.update_obs({"n": 1})  # the observation after those actions wakes the agent with it
    agent.join(1)
    assert got == [{"n": 1}]
    bridge.finish()
    assert bridge.get_action() == []


def test_closing_the_bridge_ends_a_waiting_agent():
    bridge = StepBridge(poll_s=0.05)
    bridge.update_obs({})
    errors: list = []

    def agent():
        try:
            bridge.run([{"a": 1}])
        except EpisodeOver as exc:
            errors.append(exc)

    thread = threading.Thread(target=agent)
    thread.start()
    bridge.get_action()
    bridge.close()
    thread.join(1)
    assert len(errors) == 1


def test_driver_runs_a_primitive_in_joint_actions_on_the_device():
    device, bridge = JointDevice(), StepBridge(poll_s=1.0)
    device.start(bridge)
    driver = Driver(CARD, bridge)
    goal = np.array([0.25, 0.0, CARD.table.z + 0.10])
    driven = driver.run(MoveTip("right", goal, TOP_DOWN, gripper=0.0))
    assert driven.result.success, driven.result
    assert driven.steps == len(device.actions) > 0
    assert all("right_arm_joint_state" in a and "left_arm_joint_state" in a for a in device.actions)
    pose = np.asarray(device.obs()["state"]["right_ee_pose"])
    np.testing.assert_allclose(fingertip(pose, CARD.gripper.fingertip_offset), goal, atol=CARD.reach.tolerance)
    assert driver.commands["right"] == 0.0
    bridge.finish()


def test_the_driver_stops_when_the_device_ends_the_episode():
    device, bridge = JointDevice(step_lim=3), StepBridge(poll_s=1.0)
    device.start(bridge)
    with pytest.raises(EpisodeOver):
        Driver(CARD, bridge).run(MoveTip("left", np.array([-0.25, 0.1, CARD.table.z + 0.05]), TOP_DOWN))


def test_sandbox_keeps_state_shows_the_last_value_and_reports_errors():
    box = Sandbox({"robo": "R"})
    assert box.run("import numpy as np\nx = np.arange(3)\nprint('sum', x.sum())").output == "sum 3\n"
    assert box.run("x * 2").output == "array([0, 2, 4])\n"
    failed = box.run("y = 1\nrobo + 1")
    assert not failed.ok and "TypeError" in failed.error and "line 2" in failed.error
    assert box.run("y").output == "1\n"


def test_sandbox_refuses_the_file_system_the_interpreter_and_dunders():
    for code in ("import os", "open('x')", "eval('1')", "().__class__.__subclasses__()", "from subprocess import run"):
        result = Sandbox().run(code)
        assert not result.ok and result.error.startswith("not allowed here"), code
    assert audit("import math, numpy.linalg") == []


def test_sandbox_lets_the_episode_end_through():
    box = Sandbox({"stop": lambda: (_ for _ in ()).throw(EpisodeOver("over"))}, passthrough=(EpisodeOver,))
    with pytest.raises(EpisodeOver):
        box.run("stop()")
