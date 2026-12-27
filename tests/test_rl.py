"""Trainer turns via the SDK transport and framework entry points. No external I/O."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from boltzlabs import Client, RunEnvironment, RunFinished
from boltzlabs._http import Session
from boltzlabs.integrations.harbor import HarborDataset
from boltzlabs.integrations.trl import environment_factory, reward

BASE = "/api/rl/experiments"
FIRST = {
    "episode": "roll-1", "taskId": "task1", "task": "Example", "turn": 1, "attempt": 1,
    "messages": [{"role": "user", "content": "Fix the program"}],
    "tools": [{"type": "function", "function": {"name": "submit", "parameters": {}}}],
    "done": False, "reward": 0,
}
NEXT = {**FIRST, "turn": 2, "messages": [{"role": "assistant", "content": "ok"},
        {"role": "tool", "content": "ok"}], "reward": 0.25}
LAST = {**FIRST, "turn": 3, "messages": [], "done": True, "state": "completed", "reward": 1}
SUBMIT = '{"name":"submit","arguments":{}}'


@pytest.fixture
def wire(monkeypatch):
    calls, replies = [], []
    conn = Mock()
    conn.request.side_effect = lambda method, path, body, headers: calls.append(
        (method, path, json.loads(body) if body else None, headers)
    )
    conn.getresponse.return_value.status = 200
    conn.getresponse.return_value.will_close = False
    conn.getresponse.return_value.read.side_effect = lambda: json.dumps(replies.pop(0)).encode()
    monkeypatch.setattr(Session, "_connect", lambda *_: conn)
    client = Client(url="https://example.test", api_key="test-token")
    monkeypatch.setattr("boltzlabs.rl._default_client", lambda: client)
    return client, calls, replies


def test_claim_step_and_release(wire):
    _, calls, replies = wire
    replies.extend([{"wait": True}, FIRST, {"wait": True}, NEXT, LAST, FIRST,
                    {**LAST, "state": "failed"}])
    with RunEnvironment("exp-one") as lane:
        assert lane.reset().task_id == "task1"
        second = lane.step({"name": "execute_command", "arguments": {"command": "ls"}})
        assert second.reward == 0.25 and second.observation == NEXT["messages"][1:]
        result = lane.step({"name": "submit"})
        assert result.done and result.reward == 0.75 and result.total_reward == 1
        assert len(lane.history) == 3
        with pytest.raises(RuntimeError):
            lane.step("again")
        lane.reset()
        with pytest.raises(RuntimeError):
            lane.reset()
    assert calls[0][1] == BASE + "/exp-one/episodes"
    assert calls[0][3]["Idempotency-Key"] == calls[1][3]["Idempotency-Key"]
    assert calls[5][3]["Idempotency-Key"] != calls[0][3]["Idempotency-Key"]
    assert calls[2] == calls[3] and "Idempotency-Key" not in calls[2][3]
    assert calls[2][1] == BASE + "/exp-one/episodes/roll-1"
    assert calls[2][2]["message"]["tool_calls"][0]["function"]["arguments"] == '{"command": "ls"}'
    assert calls[-1][2] == {"turn": 1, "cancel": True}
    assert all(c[3]["Authorization"] == "Bearer test-token" for c in calls)


def test_harbor_and_finished(wire):
    client, calls, replies = wire
    ds = HarborDataset("owner/demo", version="2", client=client)
    replies.extend([{"rows": [{"id": "task1"}]}, {"blocked": ""}, {"id": "exp-one"},
                    {"over": True, "state": "completed"}])
    assert ds.tasks()["rows"][0]["id"] == "task1"
    assert not ds.inspect("task1")["blocked"]
    with ds.start(["task1"], budget_usd=1, idempotency_key="launch") as lane:
        with pytest.raises(RunFinished) as exc:
            lane.reset()
        assert exc.value.state == "completed"
    assert calls[0][1] == BASE + "/datasets/open" and calls[1][1] == BASE + "/datasets/task"
    spec = calls[2][2]["spec"]
    assert calls[2][3]["Idempotency-Key"] == "launch"
    assert spec["driver"] == "trainer" and spec["dataset"] == ds.ref and spec["budgetUsd"] == 1


def test_trl_environment_protocol(wire):
    _, calls, replies = wire
    replies.extend([FIRST, NEXT, LAST])
    env = environment_factory("exp-one")()
    assert "Fix the program" in env.reset()
    assert "ok" in env.act('{"name":"execute_command","arguments":{"command":"ls"}}')
    assert reward([env], [[{"role": "assistant", "content": "Finished"}]]) == [1]
    assert calls[-1][2]["message"]["tool_calls"][0]["function"]["name"] == "submit"


def test_gymnasium(wire):
    pytest.importorskip("gymnasium")
    from boltzlabs.integrations.gymnasium import BoltzGym

    wire[2].extend([FIRST, LAST])
    env = BoltzGym("exp-one")
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs) and info["task_id"] == "task1"
    assert env.step(SUBMIT)[1:4] == (1, True, False)
    env.close()


def test_openenv(wire):
    pytest.importorskip("openenv")
    from boltzlabs.integrations.openenv import BoltzOpenEnv, ChatAction

    wire[2].extend([FIRST, NEXT, LAST])
    env = BoltzOpenEnv("exp-one")
    assert env.reset().messages == FIRST["messages"]
    assert env.step(ChatAction(message="go")).reward == 0.25
    assert env.step(ChatAction(message={"name": "submit"})).done
    assert env.state.episode_id == "roll-1" and env.state.step_count == 2
    env.close()


def test_verifiers(wire):
    pytest.importorskip("verifiers.v1")
    from verifiers.v1.utils.loaders import environment_class, taskset_class
    from boltzlabs_vf import BoltzConfig, QueueConfig

    wire[2].extend([FIRST, LAST])
    queue = QueueConfig(id="boltzlabs_vf", run_id="exp-one")
    env = environment_class("boltzlabs_vf")(BoltzConfig(taskset=queue))
    taskset = env.taskset
    assert isinstance(taskset, taskset_class("boltzlabs_vf"))

    class Interaction:
        trace = Mock()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def turn(self, prompt):
            assert "Fix the program" in prompt
            return SimpleNamespace(last_reply=SUBMIT, terminated=False)

    player = SimpleNamespace(interaction=lambda task: Interaction())
    asyncio.run(env.run(next(iter(taskset)), SimpleNamespace(player=player)))
    Interaction.trace.record_reward.assert_called_once_with("boltzlabs", 1)


def test_verl_loop_masks_environment_tokens(wire, monkeypatch):
    # Exercise the loop without importing torch or starting an inference worker.
    base = SimpleNamespace(AgentLoopBase=object, AgentLoopOutput=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "verl.experimental.agent_loop.agent_loop", base)
    monkeypatch.setenv("BOLTZLABS_RUN_ID", "exp-one")
    from boltzlabs.integrations.verl import BoltzAgentLoop

    class Loop(BoltzAgentLoop):
        rollout_config = SimpleNamespace(response_length=10)
        tokenizer = SimpleNamespace(decode=lambda *a, **kw: SUBMIT)

        async def ct_build_initial_tokens(self, messages):
            return [1, 2]

        async def ct_merge_assistant_token(self, tokens, reply, mask, probs, **kwargs):
            return SimpleNamespace(token_ids=tokens + reply), mask + [1], None

        async def ct_merge_context_msg(self, old, new, tokens, mask, probs):
            return SimpleNamespace(token_ids=tokens + [4]), mask + [0], None

        async def generate(self, **kwargs):
            return SimpleNamespace(token_ids=[3], log_probs=None)

    wire[2].extend([FIRST, NEXT, LAST])
    loop = Loop()
    loop.server_manager = loop
    result = asyncio.run(loop.run({}))
    assert result.prompt_ids == [1, 2] and result.response_ids == [3, 4, 3]
    assert result.response_mask == [1, 0, 1] and result.reward_score == 1
