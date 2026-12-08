"""The deployment loop, against a fake TASK_ENV with RoboDojo's episode bookkeeping."""

from __future__ import annotations

import pytest

from ActBridge_Agent import deploy


class FakeEnv:
    """Mirrors eval_env.py: success starts True; the episode ends on success or at the step limit."""

    def __init__(self, succeed_after: int | None = None, step_lim: int = 50):
        self.success, self.end = [True], False
        self.take_action_cnt = [0]
        self.succeed_after, self.step_lim = succeed_after, step_lim
        self.obs_calls = 0
        self.writes: list[str] = []

    def __setattr__(self, name, value):
        if getattr(self, "writes", None) is not None and name not in {"end", "obs_calls"}:
            self.writes.append(name)
        object.__setattr__(self, name, value)

    def get_obs(self):
        self.obs_calls += 1
        return {"state": {}}

    def take_action(self, action):
        assert not self.end
        self.take_action_cnt[0] += 1

    def is_episode_end(self):
        if not self.end:
            if self.succeed_after is not None and self.take_action_cnt[0] >= self.succeed_after:
                self.end = True
            elif self.take_action_cnt[0] >= self.step_lim:
                self.end, self.success[0] = True, False
        return self.end


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.sent: list[dict] = []
        self.calls: list[str] = []

    def call(self, func_name, obs=None):
        self.calls.append(func_name)
        if func_name == "update_obs":
            self.sent.append(obs)
        elif func_name == "get_action":
            return next(self.replies)


def test_a_waiting_policy_is_asked_again_without_stepping_or_new_observations():
    env = FakeEnv(succeed_after=4)
    client = FakeClient([{"wait": True}, {"wait": True}, [{"s": 0}, {"s": 1}], {"wait": True}, [{"s": 2}, {"s": 3}]])
    deploy.eval_one_episode(env, client)
    assert env.success == [True] and env.take_action_cnt == [4]
    assert client.calls == ["reset", "update_obs", "get_action", "get_action", "get_action",
                            "update_obs", "get_action", "get_action"]


def test_observations_carry_nothing_from_the_env_object():
    env = FakeEnv(succeed_after=1)
    env.task_name, env.env_seeds = "push_T", [7]
    client = FakeClient([[{"s": 0}]])
    deploy.eval_one_episode(env, client)
    assert client.sent == [{"state": {}}]  # get_obs() as it is: no step limit, step counter, task name or seed


def test_the_loop_reads_only_the_standard_calls_of_the_environment():
    class Strict(FakeEnv):
        def __getattribute__(self, name):
            if name in {"step_lim", "take_action_cnt", "success"} and Strict.watching:
                raise AssertionError(f"deploy.py read TASK_ENV.{name}")
            return object.__getattribute__(self, name)

    Strict.watching = False
    env = Strict(succeed_after=3)
    real_end, real_take = FakeEnv.is_episode_end, FakeEnv.take_action

    def unwatched(method):
        def call(self, *args):
            Strict.watching = False
            try:
                return method(self, *args)
            finally:
                Strict.watching = True
        return call

    Strict.is_episode_end, Strict.take_action = unwatched(real_end), unwatched(real_take)
    Strict.watching = True
    try:
        deploy.eval_one_episode(env, FakeClient([[{"s": i} for i in range(3)]]))
    finally:
        Strict.watching = False
    assert env.end


def test_the_loop_never_writes_to_the_environment():
    env = FakeEnv(step_lim=6)
    env.writes.clear()
    deploy.eval_one_episode(env, FakeClient([[{"s": i} for i in range(3)]] * 2))
    assert env.writes == [] and env.success == [False]  # the step limit ended it, as RoboDojo itself decides


def test_every_step_streams_a_frame():
    env = FakeEnv(succeed_after=5)
    deploy.eval_one_episode(env, FakeClient([[{"s": i} for i in range(5)]]))
    assert env.obs_calls == 1 + 4  # the decision observation, then one per step but the last


def test_an_empty_chunk_is_refused_not_played():
    with pytest.raises(ValueError):
        deploy.eval_one_episode(FakeEnv(), FakeClient([[]]))


def test_batched_evaluation_is_declined():
    with pytest.raises(NotImplementedError):
        deploy.eval_one_episode_batch(FakeEnv(), FakeClient([]))
