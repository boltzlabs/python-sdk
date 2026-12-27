"""Hugging Face TRL's GRPOTrainer environment_factory and reward_funcs hooks."""

from concurrent.futures import ThreadPoolExecutor

from ..rl import RunEnvironment, text_action


def environment_factory(run_id):
    """Return a class. TRL makes a separate instance per generation."""
    class Episode:
        def reset(self, **kwargs) -> str:
            if hasattr(self, "_lane"):
                self._lane.close()
            self._lane = RunEnvironment(run_id)
            try:
                turn = self._lane.reset()
            except BaseException:
                self._lane.close()
                raise
            if turn.tools:
                return "Use the act tool for each JSON action.\n" + turn.as_text()
            return turn.as_text()

        def act(self, action: str) -> str:
            """Take one step in the current BoltzLabs task.

            Args:
                action: One JSON tool call with name and arguments, or text for a text task.

            Returns:
                What happened, or confirmation that the episode ended.
            """
            turn = self._lane.current
            if turn.done:
                return "The episode has ended."
            turn = self._lane.step(text_action(action, turn.tools))
            return "The episode has ended." if turn.done else turn.as_text()

        def _score(self, completion):
            with self._lane as lane:
                if not lane.current.done:
                    if any(t["function"]["name"] == "submit" for t in lane.current.tools):
                        lane.step({"name": "submit"})
                    elif not lane.current.tools:
                        if isinstance(completion, list):
                            completion = next((m.get("content", "") for m in reversed(completion)
                                               if m.get("role") == "assistant"), "")
                        lane.step(completion or "")
                return lane.current.total_reward if lane.current.state == "completed" else None

    return Episode


def reward(environments, completions, **kwargs):
    """Use the server's verified return and omit failed or interrupted attempts."""
    if len(environments) != len(completions):
        raise ValueError("Expected one environment per completion")
    with ThreadPoolExecutor() as pool:
        return list(pool.map(lambda env, answer: env._score(answer), environments, completions))
