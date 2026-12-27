"""Verifiers discovers this package as both taskset and environment."""

import asyncio
from typing import Iterator

import verifiers.v1 as vf
from pydantic import Field

from boltzlabs import RunEnvironment
from boltzlabs.rl import text_action

__all__ = ["BoltzTaskset", "BoltzEnv"]


class QueueData(vf.TaskData):
    run_id: str


class QueueTask(vf.Task[QueueData]):
    pass


class QueueConfig(vf.TasksetConfig):
    run_id: str
    episodes: int = Field(default=1, ge=1)


class BoltzTaskset(vf.Taskset[QueueTask, QueueConfig]):
    def load(self) -> Iterator[QueueTask]:
        for idx in range(self.config.episodes):
            yield QueueTask(QueueData(name=f"Episode {idx + 1}", run_id=self.config.run_id),
                            self.config.task)


class BoltzConfig(vf.EnvConfig):
    player: vf.AgentConfig = vf.AgentConfig()


class BoltzEnv(vf.Env[BoltzConfig]):
    async def run(self, task, agents):
        lane = RunEnvironment(task.data.run_id)
        try:
            turn = await asyncio.to_thread(lane.reset)
            async with agents.player.interaction(task) as exchange:
                while not turn.done:
                    reply = await exchange.turn(turn.as_text())
                    if reply.terminated:
                        break
                    action = text_action(reply.last_reply, turn.tools)
                    turn = await asyncio.to_thread(lane.step, action)
            if turn.done and turn.state != "completed":
                raise RuntimeError(turn.reason or turn.state)
            exchange.trace.record_reward("boltzlabs", turn.total_reward if turn.done else 0.0)
        finally:
            await asyncio.to_thread(lane.close)
