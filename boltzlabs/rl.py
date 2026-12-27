"""One lane of a BoltzLabs run driven by the customer's trainer."""

import json
import re
import uuid
from dataclasses import dataclass

from .client import Client, _default_client
from .errors import BoltzLabsError

_BASE = "/api/rl/experiments"


class RunFinished(BoltzLabsError):
    """The trainer cannot claim another episode from this run."""

    def __init__(self, result):
        self.state = result.get("state", "")
        self.reason = result.get("reason", "")
        super().__init__(self.reason or self.state or "No more episodes")


@dataclass(frozen=True)
class Turn:
    """A turn's new chat messages, incremental reward and episode return."""

    episode: str
    task_id: str
    task: str
    attempt: int
    turn: int
    messages: list
    tools: list
    reward: float
    total_reward: float
    done: bool
    state: str
    reason: str

    @property
    def observation(self):
        """The model's new inputs. The echoed assistant message is in messages."""
        return [m for m in self.messages if m["role"] != "assistant"]

    def as_text(self):
        """Model input for text-only bridges, with tool schemas on the first turn."""
        if self.tools and self.turn == 1:
            return (
                'Reply with a JSON object {"name":"tool_name","arguments":{...}}. '
                "Choose one of these tools: " + json.dumps(self.tools) + "\n"
                + json.dumps(self.observation)
            )
        return json.dumps(self.observation)


def _message(action):
    """Accept text, a chat assistant message or a single structured tool call."""
    if isinstance(action, str):
        return {"content": action}
    if not isinstance(action, dict):
        raise TypeError("Expected text, an assistant message or a tool call")
    if "name" in action:
        args = action.get("arguments", {})
        if not isinstance(args, dict) or not isinstance(action["name"], str):
            raise ValueError("A tool needs a name and an arguments object")
        return {"content": "", "tool_calls": [{
            "id": "call_" + uuid.uuid4().hex, "type": "function",
            "function": {"name": action["name"], "arguments": json.dumps(args)},
        }]}
    if action.get("role", "assistant") != "assistant" or not (
        "content" in action or action.get("tool_calls")
    ):
        raise ValueError("Expected an assistant message with content or tool_calls")
    message = {"content": action.get("content") or ""}
    if action.get("tool_calls"):
        message["tool_calls"] = action["tool_calls"]
    return message


def text_action(text, tools):
    """Interpret tool JSON only in tool mode. Preserve plain answers verbatim."""
    if tools:
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(
                obj.get("arguments", {}), dict
            ):
                return obj
        except (ValueError, TypeError):
            pass
    return text


class RunEnvironment:
    """Attach to an existing trainer run. One instance drives one episode at once.

    Use separate instances per parallel lane. Closing a lane releases its active
    episode only. Stop the entire run explicitly with stop() if you own it.
    """

    def __init__(self, run_id, *, client=None):
        if not isinstance(run_id, str) or not re.fullmatch(r"exp-[A-Za-z0-9_-]+", run_id):
            raise ValueError("Expected a BoltzLabs run ID starting with exp-")
        self.run_id = run_id
        self._base = _BASE + "/" + run_id
        self._owned = client is None
        if client is None:
            # A long poll must not block all the other lanes on the shared socket.
            source = _default_client()
            client = Client(url=source.url, api_key=source._api_key, timeout=source.timeout)
        self._client = client
        self._key = None
        self._closed = False
        self.current = None
        self.history = []

    @staticmethod
    def tasks(dataset, *, offset=0, client=None):
        """List a page of tasks from an environment, Harbor, GitHub or Hugging Face."""
        return (client or _default_client())._post(
            _BASE + "/datasets/open", {"product": "rl", "ref": dataset, "offset": offset}
        )

    @classmethod
    def start(cls, dataset, task_ids, *, attempts=1, max_steps=32, timeout_s=300,
              concurrency=1, budget_usd=0, environment="", actions="tools",
              name="", mode="default", internet=False, idempotency_key=None, client=None):
        """Start a billable trainer run and attach. Pass a dataset reference and task IDs."""
        if isinstance(task_ids, str) or not task_ids:
            raise ValueError("Pass the task IDs as a nonempty list")
        spec = {
            "product": "rl", "driver": "trainer", "dataset": dataset, "taskIds": list(task_ids),
            "name": name, "attempts": attempts, "maxSteps": max_steps, "timeoutS": timeout_s,
            "concurrency": concurrency, "budgetUsd": budget_usd, "environment": environment,
            "actions": actions, "mode": mode, "internet": internet,
        }
        result, _ = (client or _default_client())._session.call(
            "POST", _BASE, {"spec": spec}, idempotency_key=idempotency_key or uuid.uuid4().hex
        )
        return cls(result["id"], client=client)

    def _poll(self, episode="", body=None, key=None):
        path = self._base + "/episodes"
        if episode:
            path += "/" + episode
        while True:
            data, _ = self._client._session.call("POST", path, body, idempotency_key=key)
            if data.get("over"):
                self._key = None
                self.current = None
                raise RunFinished(data)
            if not data.get("wait"):
                break
        previous = self.current if episode else None
        total = float(data["reward"])
        self.current = Turn(
            episode=data["episode"], task_id=data.get("taskId", ""), task=data.get("task", ""),
            attempt=data.get("attempt", 0), turn=data["turn"], messages=data.get("messages") or [],
            tools=previous.tools if previous else data.get("tools") or [],
            reward=total - (previous.total_reward if previous else 0.0), total_reward=total,
            done=data["done"], state=data.get("state", ""), reason=data.get("reason", ""),
        )
        self.history.extend(self.current.messages)
        return self.current

    def reset(self):
        """Claim the next scheduled task. Retrying uses the original claim key."""
        if self._closed:
            raise RuntimeError("This environment is closed")
        if self.current and not self.current.done:
            raise RuntimeError("Finish or cancel the active episode before reset")
        self.history.clear()
        self._key = self._key or uuid.uuid4().hex
        turn = self._poll(key=self._key)
        self._key = None
        return turn

    def step(self, action):
        """Answer once with text, a tool call or an assistant chat message."""
        if self._closed or not self.current or self.current.done:
            raise RuntimeError("Call reset() before taking a step")
        return self._poll(self.current.episode, {
            "turn": self.current.turn, "message": _message(action),
        })

    def cancel(self):
        """End only this attempt. It is recorded as failed, without a score."""
        while self.current and not self.current.done:
            try:
                self._poll(self.current.episode, {"turn": self.current.turn, "cancel": True})
            except RunFinished:
                break

    def stop(self):
        """Stop the entire run, including other lanes. Explicit opt-in only."""
        result = self._client._post(self._base + "/stop")
        self.current = None
        self.close()
        return result

    def close(self):
        if self._closed:
            return
        try:
            self.cancel()
        finally:
            self._closed = True
            if self._owned:
                self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
