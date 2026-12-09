"""Device constants of the dual X5 workcell, computed from RoboDojo's own files and nothing else.

No simulator, no episode and no task layout is involved: the inputs are the robot's URDF and finger mesh, the robot,
camera and scene configuration, and the camera templates. The output is what `robodojo_dual_x5.yaml` holds under
`arms`, `gripper.fingertip_offset`, `cameras`, `table` and `kinematics` (`joints`, `base_yaw_deg`, `joint_limit`).

    python calibration/derive_device.py --robodojo /path/to/RoboDojo > calibration/derive_device.log

Files read (relative to the RoboDojo checkout):
    Assets/Robots/x5/X5A.urdf, Assets/Robots/x5/meshes/link7.STL, Assets/Robots/x5/robot_config.yml,
    env_cfg/robot/dual_x5.yml, env_cfg/camera/camera_config.yml, env_cfg/camera/template.py, env_cfg/scene/default.yml
"""

from __future__ import annotations

import argparse
import ast
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml


def rot(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def rpy(r: float, p: float, y: float) -> np.ndarray:
    """URDF roll-pitch-yaw: fixed axes x, y, z."""
    return rot("z", y) @ rot("y", p) @ rot("x", r)


def euler_xyz_intrinsic(deg: list[float]) -> np.ndarray:
    """The camera configuration's `ori`, degrees about the camera's own x, then y, then z."""
    a, b, c = (math.radians(v) for v in deg)
    return rot("x", a) @ rot("y", b) @ rot("z", c)


def quat_wxyz(m: np.ndarray) -> list[float]:
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return [w, x, y, z]


def transform(xyz: list[float], rotation: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation, xyz
    return m


def stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    record = np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attribute", "<u2")])
    return np.frombuffer(data, dtype=record, count=count, offset=84)["vertices"].reshape(-1, 3)


def templates(path: Path) -> dict[str, dict]:
    """The camera templates (module-level dict literals of template.py), read without importing it."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            found[node.targets[0].id.lower()] = ast.literal_eval(node.value)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robodojo", type=Path, required=True)
    root = parser.parse_args().robodojo
    x5 = root / "Assets/Robots/x5"
    urdf = ET.parse(x5 / "X5A.urdf").getroot()
    joints = {j.get("name"): j for j in urdf.findall("joint")}

    def origin(name: str) -> tuple[list[float], list[float]]:
        o = joints[name].find("origin")
        return [float(v) for v in o.get("xyz").split()], [float(v) for v in o.get("rpy", "0 0 0").split()]

    robot = yaml.safe_load((x5 / "robot_config.yml").read_text())
    arms = yaml.safe_load((root / "env_cfg/robot/dual_x5.yml").read_text())["robots"]
    cameras = yaml.safe_load((root / "env_cfg/camera/camera_config.yml").read_text())
    scene = yaml.safe_load((root / "env_cfg/scene/default.yml").read_text())
    lens = templates(root / "env_cfg/camera/template.py")
    out: dict = {}

    # Arms: mount positions, and the base link's turn about +z.
    out["arms"] = {side: {"base": arm["default_root_pos"]} for side, arm in zip(("left", "right"), arms)}
    w, _, _, z = arms[0]["default_root_rot"]
    out["kinematics"] = {"base_yaw_deg": round(math.degrees(2 * math.atan2(z, w)), 3), "joints": []}
    for name in robot["arm_joints_name"]:
        xyz, angles = origin(name)
        out["kinematics"]["joints"].append({"origin_xyz": xyz, "origin_rpy": angles,
                                            "axis": [float(v) for v in joints[name].find("axis").get("xyz").split()]})
    limit = joints[robot["ee_joints"]].find("limit")
    out["kinematics"]["joint_limit"] = min(abs(float(limit.get("lower"))), abs(float(limit.get("upper"))))

    # Fingertips: the far end of the finger mesh along the flange's +x, from the flange (link6) origin.
    finger = joints[robot["gripper_joints_name"][0]]
    finger_xyz, _ = origin(finger.get("name"))
    mesh = finger.find("child").get("link")
    tip = float(stl_vertices(x5 / "meshes" / f"{mesh}.STL")[:, 0].max()) + finger_xyz[0]
    out["gripper"] = {"fingertip_offset": round(tip, 4), "robot_config_gripper_bias": robot["gripper_bias"]}

    # Cameras. Isaac Sim renders square pixels from the horizontal aperture, so fy = fx.
    def intrinsics(kind: str) -> dict:
        t = lens[kind.lower()]
        width, height = t["resolution"]
        f = width * t["focal_length"] / t["horizontal_aperture"]
        return {"width": width, "height": height, "fx": f, "fy": f, "cx": width / 2, "cy": height / 2}

    head = cameras["cam_head"]["camera"]
    out["cameras"] = {"cam_head": {**intrinsics(head["type"]), "mount_arm": None, "position": head["pos"],
                                   "quat": quat_wxyz(euler_xyz_intrinsic(head["ori"]))}}
    wrist = robot["camera"][0]
    chain = np.eye(4)
    link = wrist["link"]
    path = []
    while link != robot["ee_link"]:  # walk the fixed joints from the camera link up to the flange
        joint = next(j for j in joints.values() if j.find("child").get("link") == link)
        path.append(joint.get("name"))
        link = joint.find("parent").get("link")
    for name in reversed(path):
        xyz, angles = origin(name)
        chain = chain @ transform(xyz, rpy(*angles))
    chain = chain @ transform(wrist["pos"], euler_xyz_intrinsic(wrist["ori"]))
    for side in ("left", "right"):
        out["cameras"][f"cam_{side}_wrist"] = {**intrinsics(wrist["type"]), "mount_arm": side,
                                               "position": chain[:3, 3].tolist(), "quat": quat_wxyz(chain[:3, :3])}

    # Table top: the table's centre height plus half its thickness.
    table = scene["Table"]
    out["table"] = {"z": round(table["default_pos"][2] + table["scale"][2] / 2, 4)}
    print(yaml.safe_dump(out, sort_keys=False, default_flow_style=None, width=120))


if __name__ == "__main__":
    main()
