#!/usr/bin/env python3
"""The loop, end to end. A random agent on a real bug, many copies at once.

Each environment is examples/dotenv_env: python-dotenv with a real upstream bug
put back. The agent reads, writes and runs the hidden tests; reward is 1 only
for a real fix.

    # against a worker on your laptop (`cd rlworker && make up`)
    python examples/train_loop.py --direct http://127.0.0.1:9877 --token xxx -n 64

    # against the platform
    BOLTZLABS_API_KEY=ak_... python examples/train_loop.py \
        --url https://boltzlabs.cloud -n 1000

There is no learning in here — a random agent is enough to exercise the shape a
trainer has, which is what this file is for. What it prints is the part that is
actually interesting: worker time and round trip side by side, and environments
per gigabyte.
"""

import argparse
import os
import statistics
import time

import numpy as np

from boltzlabs import RLPool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="control plane, e.g. https://boltzlabs.cloud")
    ap.add_argument("--api-key")
    ap.add_argument("--direct", help="a worker directly, e.g. http://127.0.0.1:9877")
    ap.add_argument("--token", help="worker token, with --direct")
    ap.add_argument("-n", type=int, default=64, help="environments")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--env-dir", default=None, help="default: examples/dotenv_env")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    env_dir = args.env_dir or os.path.join(here, "dotenv_env")

    # The agent's possible moves. The repository copy here holds the upstream
    # fix, so one write repairs the bug and another leaves it broken.
    target = "src/dotenv/parser.py"
    with open(os.path.join(here, "dotenv_env", "repo", target)) as f:
        fixed = f.read()
    broken = fixed.replace('stream.read().removeprefix("\\ufeff")', "stream.read()")
    moves = [
        {"op": "read", "path": target},
        {"op": "write", "path": target, "content": fixed},
        {"op": "write", "path": target, "content": broken},
        {"op": "test"},
    ]

    t0 = time.perf_counter()
    pool = RLPool(
        env_dir=env_dir,
        n=args.n,
        url=args.url,
        api_key=args.api_key,
        direct=args.direct,
        worker_token=args.token,
        name="train_loop",
    )
    create_s = time.perf_counter() - t0

    print(f"pool {pool.pool_id}: {pool.ready}/{pool.n} environments in {create_s:.1f}s")
    if pool.spawn_ms:
        print(
            f"  cold start  p50 {pool.spawn_ms.get('p50', 0):.1f} ms   "
            f"p99 {pool.spawn_ms.get('p99', 0):.1f} ms"
        )

    with pool:
        obs = pool.reset(seed=0)
        rng = np.random.default_rng(0)

        worker_ms, roundtrip_ms = [], []
        total_reward = 0.0
        episodes = 0

        loop_started = time.perf_counter()
        for _ in range(args.steps):
            # The agent. Replace this line with a model that reads the issue and
            # writes a patch, and the rest of the loop is unchanged — that is the
            # point of the shape.
            actions = [moves[i] for i in rng.integers(0, len(moves), size=pool.n)]

            obs, rewards, dones, infos = pool.step(actions)

            total_reward += float(rewards.sum())
            episodes += int(dones.sum())
            worker_ms.append(pool.timing.worker_ms)
            roundtrip_ms.append(pool.timing.roundtrip_ms)

            if dones.any():
                # One request, only for the environments that finished. The rest
                # keep running — resetting all N here would throw away every
                # in-flight episode.
                obs = pool.reset(where=dones)

        wall = time.perf_counter() - loop_started

        p = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
        print(f"\n{args.steps} steps x {pool.n} environments in {wall:.1f}s")
        print(f"  {args.steps * pool.n / wall:,.0f} environment-steps/sec, {episodes} episodes")
        print(f"  mean reward per step  {total_reward / (args.steps * pool.n):+.4f}")
        print(
            f"  worker      p50 {p(worker_ms, .5):6.2f} ms   p99 {p(worker_ms, .99):6.2f} ms"
        )
        print(
            f"  round trip  p50 {p(roundtrip_ms, .5):6.2f} ms   p99 {p(roundtrip_ms, .99):6.2f} ms"
            f"   (overhead p50 {p(roundtrip_ms, .5) - p(worker_ms, .5):.2f} ms)"
        )

        st = pool.status()
        per_env = st.get("pss_bytes_per_env")
        if per_env:
            print(
                f"  memory      {per_env / 1e6:.1f} MB PSS per environment"
                f"  →  {int(1e9 / per_env):,} environments per GB"
            )
        else:
            print("  memory      not reported (PSS needs Linux smaps_rollup)")

    print("\npool closed")


if __name__ == "__main__":
    main()
