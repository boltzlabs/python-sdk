"""Typed OpenEnv environment. Construct one instance per concurrent session."""

from typing import Any, Dict, List, Union

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State

from ..rl import RunEnvironment


class ChatAction(Action):
    message: Union[str, Dict[str, Any]]


class ChatObservation(Observation):
    messages: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]


class BoltzOpenEnv(Environment[ChatAction, ChatObservation, State]):
    def __init__(self, run_id, *, client=None):
        super().__init__()
        self.env = RunEnvironment(run_id, client=client)
        self._state = State()

    @property
    def state(self):
        return self._state

    def _observe(self, turn):
        self._state = State(episode_id=turn.episode, step_count=turn.turn - 1)
        return ChatObservation(
            messages=turn.observation, tools=turn.tools, reward=turn.reward, done=turn.done,
            metadata={"task_id": turn.task_id, "attempt": turn.attempt,
                      "state": turn.state, "reason": turn.reason, "total_reward": turn.total_reward},
        )

    def reset(self, seed=None, episode_id=None, **kwargs):
        # Task order, episode IDs and seeds are owned by the selected run.
        self.env.cancel()
        return self._observe(self.env.reset())

    def step(self, action, timeout_s=None, **kwargs):
        return self._observe(self.env.step(action.message))

    def close(self):
        self.env.close()
