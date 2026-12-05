# actbridge

The device layer of ActBridge_Agent. It holds what is true of the robot, for every task. The RoboDojo layer is
`../src/actbridge_robodojo/`; it holds the prompt frame and how an episode runs.

| Part | Where | What |
| --- | --- | --- |
| Device card | `device/card.py`, `devices/robodojo_dual_x5.yaml` | the robot's constants (mounts, cameras, gripper, kinematics, motion step lengths), each with where it came from (`lessons`; never shown to the model) |
| Kinematics | `kinematics.py`, `geometry.py` | forward kinematics of the X5 from `X5A.urdf`, joint-space IK from the current joints |
| Primitives | `primitives/` | closed-loop motions written as generators: yield an action chunk, get the observation after it, return a `PrimitiveResult` |
| Perception | `perception/` | pinhole cameras, rays and triangulation, mask measurement (`segment.py`), SAM 3 in process or as a local service (`sam3_masks.py`) |
| Code agent | `agent/` | `StepBridge` (synchronous agent ↔ `update_obs`/`get_action`), `Driver` (primitives in joint actions), `Sandbox`, `robo`, `CodeAgent` (the Responses API tool loop), `CodeAgentPolicy` (one agent thread per episode), `knowledge.md` |
| Model client | `llm/gateway.py` | Responses API client (`HttpGatewayClient`) |
| Server | `server/ws.py` | a standalone WebSocket server speaking XPolicyLab's protocol, for local runs without XPolicyLab |

Tests: `tests/` (run from the adapter directory with `uv run pytest -q`).
