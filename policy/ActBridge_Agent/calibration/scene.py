"""The calibration scene: RoboDojo's workcell with no task in it. Runs in RoboDojo's own Python environment.

    cd <RoboDojo> && python <here>/scene.py --robodojo <RoboDojo> --port 19777

Built from RoboDojo's own managers, so the arms, their controller, the gripper mapping and the cameras are the
benchmark's: `TaskEnv` (robot, scene and camera managers) with `env_cfg/{sim/sim_config, scene/default,
robot/dual_x5, camera/camera_config, arx_x5}.yml`. What is in the scene: the two X5 arms, the room, the table, the
ground, the three cameras, and the primitive shapes of grid.py (IsaacLab cuboids and cylinders; the ones not in
use lie on the ground under the table). The camera stand, a decoration of the evaluation layouts, is left out.

Not used, imported or read: anything under `task/`, any `Assets/Eval_Layout` file, any object asset, the reward
manager, the seed manager, the evaluation client (`src/eval_client`), cuRobo (joint actions need no planner).

A joint action is played as the evaluation client plays it (`EvalEnv.take_action_batch` and
`process_control_info`, RoboDojo a2bf7a7: the gripper command mapped to the finger joints, ten physics steps per
action, the first eight interpolated from the measured joints). Those forty lines are repeated here because they are methods of a class that cannot be built without a task; they match
RoboDojo at the commit named above, and the run's log records the commit it ran on.

It serves one client over TCP, one JSON object per line:
    {"op": "reset", "object": name | null, "pose": [x, y, z, qw, qx, qy, qz]}   object onto the table, others parked
    {"op": "reset_robot"}                                                       arms back to their start joints
    {"op": "run", "actions": [...]}    joint actions (XPolicyLab keys); answers the state after every action
    {"op": "image", "camera": name, "path": file}                               render, save that camera's image
    {"op": "close"}
A state is {"state": the observation's robot state, "fingers": measured finger joints, "object": pose | null}.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from copy import deepcopy
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--robodojo", required=True, help="RoboDojo checkout")
parser.add_argument("--port", type=int, default=19777)
known, rest = parser.parse_known_args()
ROOT = Path(known.robodojo).resolve()
HERE = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(HERE)]

from isaaclab.app import AppLauncher  # noqa: E402

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

launcher_parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(launcher_parser)
launcher_args = launcher_parser.parse_args(rest)
launcher_args.headless = True
launcher_args.enable_cameras = True
launcher_args.kit_args = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
add_zero_delay_kit_args(launcher_args)
app = AppLauncher(launcher_args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402

from env.environment.task_env import TaskEnv  # noqa: E402
from env.global_configs import ENV_CONFIG_PATH  # noqa: E402
from env.observation_manager.obs_manager import ObsManager  # noqa: E402
from utils.load_file import load_yaml  # noqa: E402

import grid  # noqa: E402

OBJECTS = grid.objects()
SETTLE_STEPS = 250  # physics steps after an object is placed (1 s)


def parked(index: int) -> tuple[float, float, float]:
    """Where an unused object lies: on the ground under the table, out of every camera's view."""
    return (-0.5 + 0.2 * (index % 6), -0.4 + 0.15 * (index // 6), 0.2)


def object_cfg(spec: dict, index: int) -> RigidObjectCfg:
    common = dict(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=spec["mass"]),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=spec["friction"],
                                                        dynamic_friction=spec["friction"], restitution=0.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.25, 0.2)),
    )
    if spec["shape"] == "cuboid":
        spawn = sim_utils.CuboidCfg(size=(spec["width"], spec["width"], spec["height"]), **common)
    else:
        spawn = sim_utils.CylinderCfg(radius=spec["width"] / 2, height=spec["height"], axis="Z", **common)
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + spec["name"], spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=parked(index)))


class Workcell(TaskEnv):
    def __init__(self, config, app):
        super().__init__(config, app)
        for index, spec in enumerate(OBJECTS):
            setattr(self.interactiveSceneCfg, spec["name"], object_cfg(spec, index))
        self.obs_manager = ObsManager(obs_config=OmegaConf.to_container(config.eval_cfg.observation), num_envs=1,
                                      dt=self.dt, task_name="calibration", description_cfg={},
                                      seeds_per_env=self.env_seed_list)

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.obs_manager.initialize(self)


def build() -> Workcell:
    def cfg(*parts: str):
        return load_yaml(os.path.join(ENV_CONFIG_PATH, *parts))

    eval_cfg = cfg("arx_x5.yml")
    names = eval_cfg["config"]
    config = OmegaConf.create({
        "sim": cfg("sim", f"{names['sim']}.yml"), "scene": cfg("scene", f"{names['scene']}.yml"),
        "camera": cfg("camera", f"{names['camera']}.yml"), "robot": cfg("robot", f"{names['robot']}.yml"),
        "task_env": {}, "eval_cfg": eval_cfg,
    })
    OmegaConf.update(config, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(config, "sim.seed", [0], force_add=True)
    OmegaConf.update(config, "camera.default_frequency", eval_cfg["observation"]["collect_freq"], force_add=True)
    for robot in config.robot.robots:
        robot["need_planner"] = False
    env = Workcell(config, app)
    scene = OmegaConf.to_container(config.scene)
    layout = {"Background": {"intensity": scene["Background"]["intensity"], "category_name": scene["Background"]["default"]},
              "Room": scene["Room"], "Table": scene["Table"], "Ground": scene["Ground"]}
    env.scene_manager.layout_manager.set_saved_layout(0, layout)
    env.reset(seed=[0])
    env.obs_manager.reset()
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    for _ in range(10):  # the evaluation client's warm-up
        env.render()
    for index in range(200):
        env.sim_step()
        if index % 5 == 0:
            env.obs_manager.render_for_capture()
            env.obs_manager.get_obs()
    return env


class Server:
    def __init__(self, env: Workcell):
        self.env, self.robots = env, env.robot_manager
        self.interval = int(env.obs_manager.collect_interval)
        self.origin = env.env_origins[0]
        self.active: str | None = None

    # Objects ----------------------------------------------------------------------------------------

    def _place(self, name: str, pose) -> None:
        body = self.env.sim.scene[name]
        root = torch.tensor([list(pose)], dtype=torch.float32, device=body.device)
        root[0, :3] += self.origin.to(body.device)
        body.write_root_pose_to_sim(root)
        body.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=body.device))

    def _object_pose(self) -> list[float] | None:
        if self.active is None:
            return None
        data = self.env.sim.scene[self.active].data
        position = (data.root_pos_w[0] - self.origin.to(data.root_pos_w.device)).cpu().numpy()
        return [float(v) for v in (*position, *data.root_quat_w[0].cpu().numpy())]

    def reset(self, name: str | None, pose) -> dict:
        for index, spec in enumerate(OBJECTS):
            if spec["name"] != name:
                self._place(spec["name"], (*parked(index), 1.0, 0.0, 0.0, 0.0))
        self.active = name
        if name is not None:
            self._place(name, pose)
        for _ in range(SETTLE_STEPS):
            self.env.sim_step(render=False)
        return self.state()

    def reset_robot(self) -> dict:
        for arm in self.robots.robot_key:
            arm.write_joint_state_to_sim(arm.data.default_joint_pos.clone(), arm.data.default_joint_vel.clone())
        self.robots.reset()
        for _ in range(SETTLE_STEPS):
            self.env.sim_step(render=False)
        self.robots.set_robot_init_state()
        return self.state()

    # Robot ------------------------------------------------------------------------------------------

    def state(self) -> dict:
        obs = self.env.obs_manager.get_obs([0])[0]
        fingers = {}
        for robot in self.robots.robot_list:
            arm = robot.arm_name.split("_")[0]
            fingers[arm] = self.robots.get_end_effector_real_val(robot, env_idx_list=[0])[0].tolist()
        state = {key: np.asarray(value, dtype=np.float64).reshape(-1).tolist() for key, value in obs["state"].items()}
        return {"state": state, "fingers": fingers, "object": self._object_pose()}

    def _control(self, action: dict) -> dict:
        """EvalEnv.take_action_batch, action_type joint."""
        control = {}
        for robot in self.robots.robot_list:
            key = self.robots.process_name(robot.arm_name)
            control[key] = {"position": list(action[key])}
            key = self.robots.process_name(robot.gripper_name)
            low, high = robot.gripper_scale
            value = float(np.clip(action[key][0], 0, 1))
            value = value * (high - low) + low if robot.gripper_move["sign"] == 1 else (1 - value) * (high - low) + low
            control[key] = {"position": [value, value * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2]]}
        return control

    def _sequence(self, control: dict) -> list[dict]:
        """EvalEnv.process_control_info."""
        count, manager = self.interval, self.robots.control_manager
        sequence = [deepcopy(control) for _ in range(count)]
        ramp = int(np.floor(count * 0.8))
        for robot in self.robots.robot_list:
            key = self.robots.process_name(robot.arm_name)
            current = np.array(self.robots.get_joint(robot, env_idx_list=[0])[0])
            target = np.array(control[key]["position"])
            for i in range(ramp):
                alpha = (i + 1) / (ramp + 1)
                sequence[i][key]["position"] = ((1 - alpha) * current + alpha * target).tolist()
            for i in range(ramp, count):
                sequence[i][key]["position"] = target.tolist()
            key = self.robots.process_name(robot.gripper_name)
            position = control[key]["position"][0]
            last = manager.get_last_commanded_gripper(0, key)
            if last is None:
                last = self.robots.get_end_effector_real_val(robot, env_idx_list=[0])[0][0]
            low, high = robot.gripper_scale
            mimic = robot.gripper_move["mimic"]
            for i in range(ramp):
                alpha = (i + 1) / (ramp + 1)
                value = float(np.clip((1 - alpha) * last + alpha * position, low, high))
                sequence[i][key]["position"] = [value, value * mimic[1] + mimic[2]]
            value = float(np.clip(position, low, high))
            for i in range(ramp, count):
                sequence[i][key]["position"] = [value, value * mimic[1] + mimic[2]]
        return sequence

    def run(self, actions: list[dict]) -> list[dict]:
        manager, states = self.robots.control_manager, []
        for action in actions:
            manager.push([0], [self._sequence(self._control(action))])
            while not manager.control_queue[0].is_empty():
                self.env.step(meta_control_list=manager.pop([0]))
                self.env.sim_step(render=False)
            states.append(self.state())
        return states

    def image(self, camera: str, path: str) -> dict:
        self.env.obs_manager.render_for_capture()
        image = np.asarray(self.env.obs_manager.get_obs([0])[0]["vision"][camera]["color"])[..., :3]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.fromarray(image).save(path, quality=85)
        return {"shape": list(image.shape)}

    # Protocol ---------------------------------------------------------------------------------------

    def answer(self, message: dict) -> dict:
        op = message["op"]
        if op == "reset":
            return self.reset(message.get("object"), message.get("pose"))
        if op == "reset_robot":
            return self.reset_robot()
        if op == "run":
            return {"states": self.run(message["actions"])}
        if op == "image":
            return self.image(message["camera"], message["path"])
        if op == "info":
            robot = self.robots.robot_list[0]
            return {"interval": self.interval, "dt": self.env.dt, "objects": OBJECTS,
                    "gripper_scale": list(robot.gripper_scale), "ee_link": robot.ee_link_name,
                    "parked": [self.env.sim.scene[s["name"]].data.root_pos_w[0].cpu().numpy().round(3).tolist()
                               for s in OBJECTS[:3]]}
        raise ValueError(f"unknown op {op!r}")

    def serve(self, port: int) -> None:
        listener = socket.create_server(("127.0.0.1", port))
        print(f"[scene] ready on port {port}", flush=True)
        connection, _ = listener.accept()
        with connection, connection.makefile("rw") as stream:
            for line in stream:
                message = json.loads(line)
                if message["op"] == "close":
                    stream.write("{}\n")
                    stream.flush()
                    break
                try:
                    reply = self.answer(message)
                except Exception as error:  # the client decides what a failed call means
                    import traceback

                    traceback.print_exc()
                    reply = {"error": f"{type(error).__name__}: {error}"}
                stream.write(json.dumps(reply) + "\n")
                stream.flush()


if __name__ == "__main__":
    environment = build()
    try:
        Server(environment).serve(known.port)
    finally:
        environment.close()
        app.close()
