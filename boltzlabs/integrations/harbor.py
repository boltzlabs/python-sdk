"""Run tasks from the Harbor registry through BoltzLabs' native Harbor importer."""

from ..client import _default_client
from ..rl import RunEnvironment, _BASE


class HarborDataset:
    """A registry dataset. Resolves task IDs and verifier compatibility via BoltzLabs."""

    def __init__(self, name, *, version="", client=None):
        self.ref = {"source": "harbor", "name": name, "version": version}
        self._client = client

    def tasks(self, *, offset=0):
        return RunEnvironment.tasks(self.ref, offset=offset, client=self._client)

    def inspect(self, task_id, *, environment=""):
        return (self._client or _default_client())._post(
            _BASE + "/datasets/task",
            {"product": "rl", "ref": self.ref, "id": task_id, "environment": environment},
        )

    def start(self, task_ids, **options):
        return RunEnvironment.start(self.ref, task_ids, client=self._client, **options)
