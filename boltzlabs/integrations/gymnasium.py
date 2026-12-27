"""Gymnasium API for a finite queue of remote tasks."""

import string

import gymnasium as gym

from ..rl import RunEnvironment, text_action


class BoltzGym(gym.Env):
    """Text in, text out. observations are JSON-escaped chat inputs and tool hints."""

    def __init__(self, run_id, *, client=None):
        super().__init__()
        self.env = RunEnvironment(run_id, client=client)
        self.action_space = gym.spaces.Text(max_length=1 << 20, charset=string.printable)
        self.observation_space = gym.spaces.Text(max_length=64 << 20, charset=string.printable)

    @staticmethod
    def _info(turn):
        return {"episode": turn.episode, "task_id": turn.task_id, "attempt": turn.attempt,
                "state": turn.state, "reason": turn.reason, "total_reward": turn.total_reward}

    def reset(self, *, seed=None, options=None):
        # A seed only controls local random sampling. The service schedules tasks.
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        self.env.cancel()
        turn = self.env.reset()
        return turn.as_text(), self._info(turn)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Pass a printable text action or an ASCII-escaped JSON tool call")
        turn = self.env.step(text_action(action, self.env.current.tools))
        terminated = turn.done and turn.state == "completed"
        return turn.as_text(), turn.reward, terminated, turn.done and not terminated, self._info(turn)

    def close(self):
        self.env.close()
