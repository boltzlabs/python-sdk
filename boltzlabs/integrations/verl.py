"""veRL 0.10 agent loop. The policy generates text, and only policy tokens train."""

import asyncio
import os
import time
import uuid

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

from ..rl import RunEnvironment, text_action


class BoltzAgentLoop(AgentLoopBase):
    merges_context_messages = True

    async def run(self, sampling_params, **kwargs):
        lane = RunEnvironment(os.environ["BOLTZLABS_RUN_ID"])
        try:
            turn = await asyncio.to_thread(lane.reset)
            messages = [{"role": "user", "content": turn.as_text()}]
            tokens = await self.ct_build_initial_tokens(messages)
            request_id = uuid.uuid4().hex
            limit = self.rollout_config.response_length
            mask, logprobs, elapsed, n = [], None, 0.0, 0
            while not turn.done and len(mask) < limit:
                before = time.monotonic()
                output = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=tokens,
                    sampling_params={**sampling_params, "max_tokens": limit - len(mask)},
                )
                elapsed += time.monotonic() - before
                if not output.token_ids:
                    break
                merged, mask, logprobs = await self.ct_merge_assistant_token(
                    tokens, output.token_ids, mask,
                    (logprobs or []) if output.log_probs else None,
                    assistant_logprobs=output.log_probs or None,
                )
                tokens = merged.token_ids
                answer = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
                n += 1
                turn = await asyncio.to_thread(lane.step, text_action(answer, turn.tools))
                if turn.done or len(mask) >= limit:
                    break
                messages.append({"role": "assistant", "content": answer})
                updated = [*messages, {"role": "user", "content": turn.as_text()}]
                merged, extended, probs = await self.ct_merge_context_msg(
                    messages, updated, tokens, mask, logprobs,
                )
                if len(extended) >= limit:
                    break
                messages, tokens, mask, logprobs = updated, merged.token_ids, extended, probs

            if turn.done and turn.state != "completed":
                raise RuntimeError(turn.reason or turn.state)
            split = len(tokens) - len(mask)
            return AgentLoopOutput(
                prompt_ids=tokens[:split], response_ids=tokens[split:],
                response_mask=mask, response_logprobs=logprobs, num_turns=n,
                metrics={"generate_sequences": elapsed},
                reward_score=turn.total_reward if turn.done else 0.0,
                extra_fields={"boltzlabs_episode": turn.episode, "boltzlabs_task": turn.task_id},
            )
        finally:
            await asyncio.to_thread(lane.close)
