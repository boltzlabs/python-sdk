"""RLPool — N live environments behind one batched step.

    from boltzlabs import RLPool

    pool = RLPool(url="https://boltzlabs.cloud", api_key=...,
                  env_dir="./my_env", n=1000, runtime="python3")
    obs = pool.reset()
    for t in range(max_steps):
        actions = policy(obs)
        obs, rewards, dones, infos = pool.step(actions)   # ONE request
        if dones.any():
            obs = pool.reset(where=dones)
    pool.close()

The whole design follows from that one comment. A trainer produces N actions at
once and cannot proceed until it has N results, so the unit of work is the
batch: one request carries every action and comes back with every result. N
requests per step would put N network round trips inside the inner loop of
training and make any latency number this platform quotes meaningless.
"""

import base64
import time
import warnings
from dataclasses import dataclass
from urllib.parse import urlparse

import numpy as np

from . import _pack, config
from ._http import Session
from .errors import BoltzLabsError, TransportError, from_status

__all__ = ["RLPool", "Timing"]

# The public path, served by the SvelteKit origin and proxied to the control
# plane — which binds loopback and is never addressed directly. The worker's own
# routes exist so a benchmark can measure the worker with no hop in the path,
# and so the SDK can be developed against `make up` alone.
_CP_PREFIX = "/api/rl/pools"
_WORKER_PREFIX = "/worker/rl/pools"
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _step_body(actions, llm, n, local):
    """The body of a step request.

    ``llm`` is what the caller's model said for each environment. It goes only
    to BoltzLabs Desktop on this computer (a loopback address), which keeps it
    in the rollout beside the action; the platform has no use for a model's
    text, so it is not sent there.
    """
    body = {"actions": actions}
    if llm is None:
        return body
    llm = list(llm)
    if len(llm) != n:
        raise ValueError(f"expected one llm entry per environment ({n}), got {len(llm)}")
    if local:
        body["llm"] = _jsonable(llm)
    return body


@dataclass(frozen=True)
class Timing:
    """What the last call cost, split by where the time went.

    ``worker_ms`` is the batch measured on the worker itself. ``roundtrip_ms`` is
    this process's wall clock around the whole call, serialisation included.
    They are never added together and never conflated: the gap between them is
    the network and the control plane, and quoting a step latency measured from
    a trainer on another continent as if it were the worker's is a statement
    about the internet rather than about the platform.
    """

    worker_ms: float
    roundtrip_ms: float
    fanout_p50_ms: float
    fanout_p99_ms: float
    fanout_max_ms: float
    stragglers: int
    serialized: bool

    @property
    def overhead_ms(self):
        """Everything that was not the worker: transport, proxy, JSON."""
        return max(0.0, self.roundtrip_ms - self.worker_ms)

    @classmethod
    def from_wire(cls, timing, roundtrip_ms):
        t = timing or {}
        return cls(
            worker_ms=float(t.get("worker_ms", 0.0)),
            roundtrip_ms=float(roundtrip_ms),
            fanout_p50_ms=float(t.get("fanout_p50_ms", 0.0)),
            fanout_p99_ms=float(t.get("fanout_p99_ms", 0.0)),
            fanout_max_ms=float(t.get("fanout_max_ms", 0.0)),
            stragglers=int(t.get("stragglers", 0)),
            serialized=bool(t.get("serialized", False)),
        )

    def __str__(self):
        return (
            f"worker {self.worker_ms:.2f} ms | round trip {self.roundtrip_ms:.2f} ms "
            f"| overhead {self.overhead_ms:.2f} ms | p99 fan-out {self.fanout_p99_ms:.2f} ms"
            + (f" | {self.stragglers} stragglers" if self.stragglers else "")
        )


def _jsonable(value):
    """Coerce actions into something ``json`` will take.

    Policies emit numpy. The wire is JSON. This is the one place that conversion
    happens, so the cost of it shows up in ``roundtrip_ms`` where a caller can
    see it, rather than being hidden inside the transport.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class RLPool:
    """A pool of live environments on an BoltzLabs worker.

    Through the control plane, which is what a customer uses::

        RLPool(url="https://boltzlabs.cloud", api_key="ak_...",
               env_dir="./my_env", n=1000)

    Straight at a worker, for local development and for benchmarks that must not
    have a control-plane hop in the measured path::

        RLPool(direct="http://127.0.0.1:9877", worker_token="xxx",
               env_dir="./my_env", n=64)

    Either form reads its credentials from the environment when they are not
    passed: ``BOLTZLABS_URL`` / ``BOLTZLABS_API_KEY``, or ``BOLTZLABS_WORKER_URL`` /
    ``BOLTZLABS_WORKER_TOKEN``.
    """

    def __init__(
        self,
        env_dir=None,
        n=None,
        *,
        mode="default",
        url=None,
        api_key=None,
        direct=None,
        worker_token=None,
        runtime="python3",
        entrypoint=None,
        name=None,
        memory_mb=None,
        step_timeout_ms=None,
        serialize_measurement=False,
        measure_cpu=None,
        vendor_sdk=True,
        timeout=60.0,
        create_timeout=900.0,
    ):
        if mode not in ("default", "boltz"):
            raise ValueError("mode must be 'default' or 'boltz'")
        self.mode = mode
        # A pool runs an environment you wrote.
        if not env_dir:
            raise ValueError("env_dir is required: the directory holding your environment")
        if n is None:
            raise ValueError("n is required: how many environments to run at once")

        direct = direct or config.get("BOLTZLABS_WORKER_URL")
        if url and direct:
            raise ValueError("pass url= or direct=, not both")

        if direct:
            token = worker_token or config.get("BOLTZLABS_WORKER_TOKEN", "")
            # Empty is legitimate here: a worker started without RL_WORKER_TOKEN
            # accepts everything, which is what `make up` on a laptop does.
            headers = {"X-Worker-Token": token} if token else {}
            self._base, self._prefix, self.via = direct, _WORKER_PREFIX, "worker"
        else:
            # No arguments is the common case: the CLI's saved login, or the
            # environment, or the production origin. See config.py.
            url, key = config.resolve(url, api_key)
            headers = {"Authorization": f"Bearer {key}"}
            self._base, self._prefix, self.via = url, _CP_PREFIX, "platform"
            self._key = key

        self._session = Session(self._base, headers=headers, timeout=timeout)
        self._local = self.via == "platform" and urlparse(self._base).hostname in _LOOPBACK
        self._step_timeout = timeout

        body = {"n": int(n), "mode": mode, "serialize_measurement": bool(serialize_measurement)}

        self.runtime = runtime
        self.entrypoint = entrypoint or ("env.js" if runtime == "node" else "env.py")

        code, skipped_links = _pack.pack_env_dir(
            env_dir, entrypoint=self.entrypoint, vendor=vendor_sdk
        )
        self.code_bytes = len(code)
        self.skipped_symlinks = skipped_links

        body["runtime"] = runtime
        body["entrypoint"] = self.entrypoint
        body["code_tar_gz"] = base64.b64encode(code).decode("ascii")
        if name:
            body["name"] = name
        if memory_mb:
            body["memory_mb"] = int(memory_mb)
        if step_timeout_ms:
            body["step_timeout_ms"] = int(step_timeout_ms)
        if measure_cpu is not None:
            body["measure_cpu"] = int(measure_cpu)

        deadline = time.monotonic() + create_timeout
        path = self._prefix + "?wait=false" if self.via == "platform" else self._prefix
        created, _ = self._session.call("POST", path, body,
                                       timeout=min(60, create_timeout) if self.via == "platform" else create_timeout)
        pending_id = created.get("pool_id")
        pending = created.get("status") == "creating"
        try:
            while created.get("status") == "creating":
                if not pending_id:
                    raise BoltzLabsError("pool creation returned no pool id")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportError(f"pool {pending_id} creation timed out")
                time.sleep(min(1, remaining))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportError(f"pool {pending_id} creation timed out")
                created, _ = self._session.call("GET", f"{self._prefix}/{pending_id}?creation=true",
                                               timeout=min(60, remaining))
            if created.get("status") == "failed":
                raise from_status(created.get("error_status") or 500,
                                  created.get("error") or "pool creation failed", created)
            if created.get("status") and created["status"] != "running":
                raise BoltzLabsError("pool creation was cancelled")
            if pending and created.get("status") != "running":
                raise BoltzLabsError("invalid pool creation response")
        except Exception:
            if pending_id:
                try:
                    self._session.call("DELETE", f"{self._prefix}/{pending_id}", timeout=15)
                except Exception:
                    pass  # The pool remains addressable if the network is down.
            self._session.close()
            raise

        self.pool_id = created["pool_id"]
        self.n = int(created.get("n", n))
        self.ready = int(created.get("ready", self.n))
        self.spawn_ms = created.get("spawn_ms") or {}
        self.serialize_measurement = bool(serialize_measurement)

        self._obs = [None] * self.n
        self._closed = False
        self._steps = 0
        self._timing = None
        self._reset_timing = None
        self._created_at = time.time()

    # -- properties ---------------------------------------------------------

    @property
    def timing(self):
        """The last ``step``'s timing, or ``None`` before the first one."""
        return self._timing

    @property
    def reset_timing(self):
        """The last ``reset``'s timing. Kept apart from ``timing`` because a
        hard reset is a cold start and mixing the two would flatter the step
        numbers."""
        return self._reset_timing

    @property
    def steps(self):
        return self._steps

    @property
    def closed(self):
        return self._closed

    def __len__(self):
        return self.n

    def __repr__(self):
        state = "closed" if self._closed else f"{self.n} envs"
        return f"<RLPool {self.pool_id} {state} via {self.via}>"

    # -- the loop -----------------------------------------------------------

    def reset(self, seed=None, where=None, hard=False):
        """Start new episodes and return the full observation list.

        ``where`` selects a subset — a boolean mask of length n (the ``dones``
        array from ``step`` is exactly that), or a list of indices. The returned
        list is always length n regardless: the environments that were not reset
        keep the observation they last reported, so the result can go straight
        back into the policy without the caller splicing anything by hand.

        Getting that splice wrong corrupts a training run silently — the policy
        sees environment 7's observation labelled 3 — which is why it happens
        here, once, and is covered by a test.

        ``hard=True`` kills and respawns the sandboxes instead of calling the
        environment's own reset. Slower, and the only version that guarantees
        episode N+1 starts byte-identical to episode N.
        """
        self._check_open()

        indices = None if where is None else self._indices(where)
        if indices is not None and len(indices) == 0:
            # Nothing selected is not an error and must not be a request: a
            # training loop that calls reset(where=dones) unconditionally would
            # otherwise pay a round trip on every step where nothing finished.
            return list(self._obs)

        body = {"hard": bool(hard)}
        if seed is not None:
            body["seed"] = int(seed)
        if indices is not None:
            body["indices"] = indices

        started = time.perf_counter()
        res, _ = self._session.call(
            "POST", f"{self._prefix}/{self.pool_id}/reset", body, timeout=self._reset_timeout(hard)
        )
        roundtrip_ms = (time.perf_counter() - started) * 1000.0

        obs = res.get("obs") or []
        if indices is None:
            if len(obs) != self.n:
                raise BoltzLabsError(f"reset returned {len(obs)} observations, expected {self.n}")
            self._obs = list(obs)
        else:
            if len(obs) != len(indices):
                raise BoltzLabsError(
                    f"reset of {len(indices)} environments returned {len(obs)} observations"
                )
            # The worker answers in the order the indices were sent, so slot i of
            # the reply belongs to environment indices[i] — not to environment i.
            for slot, idx in enumerate(indices):
                self._obs[idx] = obs[slot]

        self._reset_timing = Timing.from_wire(res.get("timing"), roundtrip_ms)
        return list(self._obs)

    def snapshot(self):
        """Save running memory and files; return a snapshot ID owned by this pool."""
        self._check_open()
        result, _ = self._session.call(
            "POST", f"{self._prefix}/{self.pool_id}/snapshot", {}, timeout=900.0
        )
        return result["snapshot_id"]

    def restore(self, snapshot_id):
        """Restore a checkpoint and return its observations without resetting it."""
        self._check_open()
        result, _ = self._session.call(
            "POST", f"{self._prefix}/{self.pool_id}/restore",
            {"snapshot_id": snapshot_id}, timeout=900.0
        )
        observations = result.get("obs", [])
        if len(observations) != self.n:
            raise BoltzLabsError("restore returned an unexpected observation count")
        self._obs = list(observations)
        self._timing = None
        self._reset_timing = None
        return list(self._obs)

    def delete_snapshot(self, snapshot_id):
        """Release a saved checkpoint. A fork keeps its own independent copy."""
        self._check_open()
        self._session.call(
            "POST", f"{self._prefix}/{self.pool_id}/delete-snapshot",
            {"snapshot_id": snapshot_id}, timeout=900.0
        )

    def fork(self, snapshot_id, *, name=None):
        """Create an independent pool from a snapshot on the same worker."""
        import copy
        self._check_open()
        result, _ = self._session.call(
            "POST", f"{self._prefix}/{self.pool_id}/fork",
            {"snapshot_id": snapshot_id, "name": name or ""}, timeout=900.0
        )
        child = copy.copy(self)
        child.pool_id = result["pool_id"]
        child._session = Session(self._base, headers=self._session.headers, timeout=self._session.timeout)
        child._obs = list(result.get("obs") or [None] * self.n)
        child._steps = 0
        child._timing = None
        child._reset_timing = None
        child._created_at = time.time()
        child._closed = False
        return child

    def sandbox(self, index):
        """Tag work done for one sandbox: ``with pool.sandbox(i): ...``.

        Every span traced inside — boltztracer's, or the OpenTelemetry SDK's
        through ``boltztracer.rl.SpanProcessor`` — carries ``rl.pool.id`` and
        ``rl.env.index``, so BoltzLabs Desktop puts each model call on that
        sandbox's next step. Needs the ``boltztracer`` package.
        """
        if not 0 <= int(index) < self.n:
            raise ValueError(f"sandbox must be 0–{self.n - 1}, got {index}")
        try:
            from boltztracer import rl
        except ImportError as exc:
            raise ImportError(
                "pool.sandbox() needs boltztracer: pip install git+https://github.com/boltzlabs/python-tracer"
            ) from exc
        return rl.sandbox(self.pool_id, int(index))

    def traces_endpoint(self):
        """Where an OpenTelemetry exporter sends spans so the app keeps them:

            OTLPSpanExporter(**pool.traces_endpoint())

        BoltzLabs Desktop's OTLP/HTTP receiver, with its local token. Only
        through the app: the platform takes no traces.
        """
        if not self._local:
            raise BoltzLabsError("traces go to BoltzLabs Desktop; this pool talks to the platform directly")
        return {"endpoint": self._base.rstrip("/") + "/v1/traces", "headers": {"X-Boltz-Token": self._key}}

    def model_client(self, sandbox, base_url, api_key=None):
        """Settings for an OpenAI-style client whose calls are kept in the rollout.

        ``sandbox`` is the environment the calls are for; ``base_url`` and
        ``api_key`` are your model server's (vLLM, OpenAI, OpenRouter, Ollama…)::

            from openai import OpenAI
            client = OpenAI(**pool.model_client(sandbox=i, base_url="http://127.0.0.1:8000/v1"))

        Through BoltzLabs Desktop, every chat call made with that client goes
        via the app to your server unchanged and is kept with the sandbox's
        next step — the prompt, the reply, its reasoning and tool calls — so
        the rollout shows what the model did. The text stays on this computer.
        Talking to the platform directly there is no app to keep it, so this
        returns your server as it is and warns that the calls are not kept.
        """
        if not 0 <= int(sandbox) < self.n:
            raise ValueError(f"sandbox must be 0–{self.n - 1}, got {sandbox}")
        if not self._local:
            warnings.warn(
                "model calls are kept in rollouts only through BoltzLabs Desktop; "
                "this pool talks to the platform directly, so they will not be",
                stacklevel=2,
            )
            return {"base_url": base_url, "api_key": api_key or "none"}
        return {
            "base_url": self._base.rstrip("/") + "/llm/v1",
            "api_key": api_key or "none",
            "default_headers": {
                "X-Boltz-Token": self._key,
                "X-Boltz-Upstream": base_url,
                "X-Boltz-Pool": self.pool_id,
                "X-Boltz-Sandbox": str(int(sandbox)),
            },
        }

    def step(self, actions, llm=None):
        """One action per environment, one request, N results.

        ``llm`` is optional: one entry per environment saying what your model
        answered when it chose that action — its reply as text, or a dict with
        ``response`` (or ``content``), ``reasoning``, ``model``, ``prompt`` or
        ``messages``, and token counts (``usage`` as OpenAI returns it works).
        Use ``None`` for an environment whose action no model chose. Through
        BoltzLabs Desktop it is kept in the rollout, so each step's trace shows
        the model's turn; it never reaches the platform.

        Returns ``(obs, rewards, dones, infos)``:

        * ``obs``   — list of length n, arbitrary JSON, exactly what each
          environment returned
        * ``rewards`` — ``np.float32[n]``
        * ``dones``   — ``np.bool_[n]``
        * ``infos``   — list of length n, arbitrary JSON

        The two arrays are numpy because that is what a trainer's next line
        expects; obs and info stay as they came, because coercing arbitrary JSON
        into an array is a guess about the caller's observation space that this
        layer has no business making.

        An environment that missed its deadline on the worker comes back as
        ``done=True`` with zero reward and ``info["boltzlabs_straggler"]``, and is
        counted in ``pool.timing.stragglers`` — a degraded batch is visible in
        the data rather than inferred from a stall.
        """
        self._check_open()
        actions = self._normalise_actions(actions)

        # The clock starts before serialisation and stops after decoding: it is
        # the wall time the training loop actually pays for a step, not the part
        # of it that happens to be on a socket.
        started = time.perf_counter()
        res, _ = self._session.call(
            "POST",
            f"{self._prefix}/{self.pool_id}/step",
            _step_body(actions, llm, self.n, self._local),
            timeout=self._step_timeout,
        )
        obs = res["obs"]
        rewards = np.asarray(res["rewards"], dtype=np.float32)
        dones = np.asarray(res["dones"], dtype=np.bool_)
        infos = res["infos"]
        roundtrip_ms = (time.perf_counter() - started) * 1000.0

        if len(obs) != self.n:
            raise BoltzLabsError(f"step returned {len(obs)} observations, expected {self.n}")

        self._obs = list(obs)
        self._steps += 1
        self._timing = Timing.from_wire(res.get("timing"), roundtrip_ms)
        return obs, rewards, dones, infos

    # -- observability ------------------------------------------------------

    def status(self):
        """Live pool status, including the memory number that decides the bill.

        ``pss_bytes_per_env`` is proportional set size: shared pages divided
        among the processes mapping them, so it is the marginal cost of the next
        environment rather than a total that counts one shared libpython N times.
        """
        self._check_open()
        res, _ = self._session.call("GET", f"{self._prefix}/{self.pool_id}")
        return res

    def envs_per_gb(self):
        """Environments per gigabyte at the current size, or ``None`` if the
        worker could not read PSS (no ``smaps_rollup`` — a non-Linux host)."""
        per = self.status().get("pss_bytes_per_env")
        if not per:
            return None
        return 1e9 / float(per)

    # -- lifecycle ----------------------------------------------------------

    def close(self):
        """Destroy the pool. Idempotent, and safe to call from a finaliser."""
        if self._closed:
            return
        self._closed = True
        try:
            self._session.call("DELETE", f"{self._prefix}/{self.pool_id}", timeout=120.0)
        except BoltzLabsError:
            # Already gone, or the worker left the fleet. Either way the
            # environments are not running and raising here would mask whatever
            # exception was already on its way out of a `with` block.
            pass
        finally:
            self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def __del__(self):
        # A pool that is not closed is N processes still running on a rented box.
        # An interrupted script is exactly when that matters, so the finaliser
        # tries — and swallows everything, because raising during interpreter
        # teardown only produces noise nobody can act on.
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- internals ----------------------------------------------------------

    def _check_open(self):
        if self._closed:
            raise BoltzLabsError("this pool is closed")

    def _reset_timeout(self, hard):
        # A hard reset respawns sandboxes; that is a cold start, not a step, and
        # holding it to the step deadline would kill healthy pools.
        return max(self._step_timeout, 300.0) if hard else self._step_timeout

    def _indices(self, where):
        """Boolean mask or index list → the list of indices the worker wants."""
        arr = np.asarray(where)
        if arr.dtype == np.bool_:
            if arr.shape != (self.n,):
                raise ValueError(
                    f"where= is a boolean mask of shape {arr.shape}; this pool has {self.n} "
                    f"environments, so it must be ({self.n},)"
                )
            return [int(i) for i in np.flatnonzero(arr)]
        idx = [int(i) for i in np.asarray(arr).ravel()]
        for i in idx:
            if not 0 <= i < self.n:
                raise ValueError(f"index {i} out of range for a pool of {self.n}")
        return idx

    def _normalise_actions(self, actions):
        if isinstance(actions, np.ndarray):
            count = actions.shape[0] if actions.ndim else 0
        else:
            actions = list(actions)
            count = len(actions)
        if count != self.n:
            raise ValueError(
                f"expected one action per environment ({self.n}), got {count}"
            )
        return _jsonable(actions)
