"""RoboDojo deployment loop for ActBridge_Agent.

It follows `policy/demo_policy/deploy.py`, with two differences:

1. While the agent is still thinking (a model call, a computation in its Python cell), `get_action` answers
   `{"wait": True}`, and this loop asks again without stepping the simulation or sending a new observation.
   This is an explicit wait message, which CONTRIBUTING.md lets a loop keep. It keeps each request inside
   the client's timeout. Every executed action goes through `take_action` and uses one control step.
2. Each observation carries the episode's control-step limit (`step_lim`), read from the environment
   object, as the official `GPT_6_Astra_Direct_EEF` baseline does, so the agent can pace itself. Nothing else
   is read from the environment object: no step counter (the policy counts the steps it played), success
   flag, score, layout or object state. Nothing is written to it.

The policy only reads the observation sent before each `get_action`. The loop still calls `get_obs()` after
every step, because RoboDojo streams the episode video's frames from it.
"""

from XPolicyLab.utils.action_chunks import validate_action_chunk


def _with_step_limit(TASK_ENV, obs):
    step_lim = getattr(TASK_ENV, "step_lim", None)
    return obs if step_lim is None else {**obs, "step_lim": int(step_lim)}


def _waiting(actions):
    return isinstance(actions, dict) and actions.get("wait") is True


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=_with_step_limit(TASK_ENV, TASK_ENV.get_obs()))
        actions = model_client.call(func_name="get_action")
        while _waiting(actions):
            actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, TASK_ENV)
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break
            TASK_ENV.get_obs()  # streams this step's camera frames into the episode video


def eval_one_episode_batch(TASK_ENV, model_client):
    raise NotImplementedError("ActBridge_Agent runs one environment per policy server (eval_batch: false)")
