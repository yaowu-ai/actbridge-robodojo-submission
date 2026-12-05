"""Primitive contract and the runtime that drives primitives chunk by chunk.

A primitive is a generator: it yields a chunk of steps, receives the
observation taken after the chunk ran, and finally returns a PrimitiveResult.
That keeps closed-loop logic (check the outcome, then decide the next move)
readable as straight-line code, while the device keeps its chunked
request/response loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import numpy as np

from actbridge.device.card import DeviceCard
from actbridge.errors import ActBridgeError


@dataclass(frozen=True)
class ArmTarget:
    pose: np.ndarray  # flange [x, y, z, qw, qx, qy, qz]
    gripper: float
    # Arm joint positions (rad): set, the step is commanded in joint space and `pose` is not used.
    # A device action is either all joint space or all flange poses, so a joint step names every arm.
    joints: np.ndarray | None = None


Step = dict[str, ArmTarget]  # arm name -> target; arms left out hold still


class Observation(Protocol):
    @property
    def arms(self) -> tuple[str, ...]: ...

    def pose(self, arm: str) -> np.ndarray: ...

    def gripper(self, arm: str) -> float: ...


@dataclass
class PrimitiveResult:
    success: bool
    failure_code: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


PrimitiveRun = Generator[list[Step], Observation, PrimitiveResult]
PhaseLogger = Callable[..., None]


@dataclass
class PrimitiveContext:
    card: DeviceCard
    log: PhaseLogger = lambda phase, **details: None


class Primitive(ABC):
    """A parameterized, self-checking skill. Subclasses document pre/postconditions in `describe()`."""

    name: ClassVar[str]
    # "<phase>.<field>" -> what the logged number means physically. The trainer shows this
    # glossary to its proposer, which otherwise has to guess what trace readings imply.
    trace_fields: ClassVar[dict[str, str]] = {}

    @abstractmethod
    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun: ...


class Chain(Primitive):
    """Run `parts` one after another as one primitive, stopping at the first that fails (unless that part's
    index is in `optional`: a part whose shortfall the next parts do not depend on, such as a move home).

    In a flange-pose step, an arm a part leaves out holds the pose it had when that part started, with
    the gripper last commanded to it in this chain (its reading before any command). So an arm an
    earlier part moved stays where it ended, not where the chain began. Joint-space steps name every
    arm already and pass unchanged.
    Post: success when every part succeeded; else the failing part's failure code, with
    `data["failed_part"]` its index. `data["results"]` has the result of every part that ran.
    """

    name: ClassVar[str] = "chain"

    def __init__(self, parts: list[Primitive], optional: tuple[int, ...] = ()):
        self.parts, self.optional = list(parts), set(optional)

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        results: list[PrimitiveResult] = []
        commanded: dict[str, float] = {}
        for index, part in enumerate(self.parts):
            hold = {arm: ArmTarget(obs.pose(arm), commanded.get(arm, obs.gripper(arm))) for arm in obs.arms}
            run = part.run(ctx, obs)
            try:
                chunk = next(run)
                while True:
                    filled = []
                    for step in chunk:
                        if not any(target.joints is not None for target in step.values()):
                            step = {**{arm: target for arm, target in hold.items() if arm not in step}, **step}
                        commanded.update({arm: target.gripper for arm, target in step.items()})
                        filled.append(step)
                    obs = yield filled
                    chunk = run.send(obs)
            except StopIteration as stop:
                result = stop.value if isinstance(stop.value, PrimitiveResult) else PrimitiveResult(True)
            results.append(result)
            if not result.success and index not in self.optional:
                return PrimitiveResult(False, result.failure_code, {"failed_part": index, "results": results})
        return PrimitiveResult(True, data={"results": results})


Chooser = Callable[[Observation, Primitive | None, PrimitiveResult | None], Primitive]


class Runtime:
    """Drives one primitive at a time; asks `choose` for the next one whenever a primitive finishes.

    Arms a step leaves out hold the pose and gripper observed when the current
    primitive started.
    """

    MAX_CHAINED = 8  # primitives that finish without emitting a chunk, per get_action

    def __init__(self, ctx: PrimitiveContext, choose: Chooser):
        self.ctx = ctx
        self.choose = choose
        self.reset()

    def reset(self) -> None:
        self.current: Primitive | None = None
        self.run: PrimitiveRun | None = None
        self.hold: dict[str, ArmTarget] = {}
        self.last_result: PrimitiveResult | None = None
        self.history: list[tuple[str, PrimitiveResult]] = []

    def step(self, obs: Observation) -> tuple[list[Step], dict[str, ArmTarget]]:
        for _ in range(self.MAX_CHAINED):
            try:
                if self.run is None:
                    self.current = self.choose(obs, self.current, self.last_result)
                    self.hold = {arm: ArmTarget(obs.pose(arm), obs.gripper(arm)) for arm in obs.arms}
                    self.run = self.current.run(self.ctx, obs)
                    chunk = next(self.run)
                else:
                    chunk = self.run.send(obs)
            except StopIteration as stop:
                result = stop.value if isinstance(stop.value, PrimitiveResult) else PrimitiveResult(True)
                assert self.current is not None
                self.history.append((self.current.name, result))
                self.last_result = result
                self.run = None
                continue
            if not chunk:
                raise ActBridgeError(f"primitive {self.current.name!r} yielded an empty chunk")
            return chunk, self.hold
        raise ActBridgeError(f"{self.MAX_CHAINED} primitives finished without moving the device")


def trace_glossary(*primitives: type[Primitive]) -> dict[str, str]:
    glossary: dict[str, str] = {}
    for primitive in primitives:
        glossary.update(primitive.trace_fields)
    return glossary
