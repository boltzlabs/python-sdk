"""boltzlabs — sandboxes and code execution, from Python.

    from boltzlabs import Sandbox

    sb = Sandbox()                            # small / base / internet off

    print(sb.exec("pip install requests"))    # shell
    sb.terminal()                             # interactive shell

    sb.delete()                               # stops the meter

The key comes from ``BOLTZLABS_API_KEY`` in the environment or in a ``.env``.
Nothing else is required.

Everything else is a detail you can look up when you need it: ``boltzlabs.me()``,
``boltzlabs.sandboxes()``, ``boltzlabs.sandbox(id)``, ``boltzlabs.environments()``,
``boltzlabs.machines()``, ``boltzlabs.use()`` to point at another key or origin, and
``Client`` when you want to hold two.
"""

from .client import (
    APIKey,
    Client,
    Environment,
    ExecResult,
    Submission,
    Language,
    Machine,
    Sandbox,
    _default_client,
    use,
)
from .errors import (
    APIError,
    AuthError,
    BoltzLabsError,
    CapacityError,
    NotFoundError,
    PayloadTooLargeError,
    QuotaError,
    SupersededError,
    TransportError,
)

from .rl import RunEnvironment, RunFinished, Turn

__version__ = "0.1.2"

__all__ = [
    "Sandbox",
    "Client",
    "use",
    "me",
    "execute",
    "execute_batch",
    "sandbox",
    "sandboxes",
    "environments",
    "machines",
    "languages",
    "ExecResult",
    "Submission",
    "Environment",
    "RunEnvironment",
    "RunFinished",
    "Turn",
    "Machine",
    "Language",
    "APIKey",
    "BoltzLabsError",
    "TransportError",
    "APIError",
    "AuthError",
    "NotFoundError",
    "QuotaError",
    "SupersededError",
    "CapacityError",
    "PayloadTooLargeError",
    "__version__",
]


# The listing calls, without making anyone build a Client first. They share one
# lazily-built default client, so importing boltzlabs still needs no key and opens
# no socket. `_default_client()` is called inside each rather than held in a
# module attribute, because `boltzlabs.client` is already the submodule.
def me():
    """Who your key belongs to. `boltz auth status`."""
    return _default_client().me()


def sandboxes():
    """Your sandboxes. `boltz ls`."""
    return _default_client().sandboxes()


def execute(code=None, **kw):
    """Run one piece of code on the exec plane. `boltz run`.

        boltzlabs.execute("print(sum(range(101)))", language="python")
        boltzlabs.execute(file="sol.py", language=100, stdin="21", expected_output="42")

    The language is always named — an id or a code; see ``boltzlabs.languages()``.
    Returns a :class:`Submission`; see :meth:`Client.execute` for every option.
    """
    return _default_client().execute(code, **kw)


def execute_batch(submissions, **kw):
    """Run up to 20 submissions at once; see :meth:`Client.execute_batch`."""
    return _default_client().execute_batch(submissions, **kw)


def languages():
    """The language codes execution accepts. `boltz languages`."""
    return _default_client().languages()


def sandbox(id):
    """One sandbox by id. `boltz status <id>`.

    The counterpart to constructing one: ``Sandbox(...)`` creates, this reaches
    something the platform already assigned an id to.
    """
    return _default_client().sandbox(id)


def environments():
    """What a sandbox can ship with. `boltz environments`."""
    return _default_client().environments()


def machines():
    """Machines and prices. `boltz machines`."""
    return _default_client().machines()


