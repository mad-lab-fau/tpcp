"""Joblib Memory integration for prehashed calls."""

import json
import os
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import hash as joblib_hash
from joblib.externals import cloudpickle


def _injected_context():
    """Stable placeholder for the context supplied at dispatch."""


class CallArtifacts:
    def __init__(self, memory, task, scope):
        self.function = memory.cache(task.func)
        self.backend = self.function.store_backend
        self.cached = task.cached
        self.checkpoint = task.checkpoint
        if task.cached and task.pass_context:
            raise ValueError("CachedTask cannot use pass_context.")
        if task.checkpoint:
            self.task_id = json.dumps([os.path.realpath(self.backend.location), "checkpoint-v2", joblib_hash(scope)])
            return
        args = (_injected_context, *task.args) if task.pass_context else task.args
        if hasattr(self.function, "_get_args_id"):
            self.call_id = (self.function.func_id, self.function._get_args_id(*args, **task.kwargs))
        else:  # joblib 1.3
            self.call_id = self.function._get_output_identifiers(*args, **task.kwargs)
        identity = ("cached",)
        self.task_id = json.dumps([os.path.realpath(self.backend.location), identity, self.call_id])
        self.args = task.args
        self.kwargs = task.kwargs

    def reference(self, attempt):
        if self.cached:
            return json.dumps(self.call_id)
        directory = "__tpcp_checkpoints_v2__"
        return json.dumps([directory, joblib_hash(self.task_id), attempt])

    def available(self, reference):
        if self.cached:
            return self.function._is_in_cache_and_valid(self.call_id)
        return reference is not None

    @contextmanager
    def stage(self, value, duration):
        # Stage on the artifact filesystem and promote only after checking the claim.
        with TemporaryDirectory(dir=self.backend.location, prefix=".tpcp-stage-") as directory:
            stage = Path(directory)
            if self.cached:
                function = copy(self.function)
                function.store_backend = copy(self.backend)
                function.store_backend.location = directory
                function.store_backend.dump_item(self.call_id, value, verbose=0)
                function._persist_input(duration, self.call_id, self.args, self.kwargs)
                stage = stage.joinpath(*self.call_id)
            else:
                with (stage / "output.pkl").open("wb") as output:
                    cloudpickle.dump(value, output)
            yield stage

    def publish(self, reference, stage):
        destination = Path(self.backend.location).joinpath(*json.loads(reference))
        destination.mkdir(parents=True, exist_ok=True)
        if self.cached and (stage / "metadata.json").exists():
            (stage / "metadata.json").replace(destination / "metadata.json")
        (stage / "output.pkl").replace(destination / "output.pkl")

    def load(self, reference):
        if self.checkpoint:
            path = Path(self.backend.location).joinpath(*json.loads(reference), "output.pkl")
            with path.open("rb") as source:
                return cloudpickle.load(source)
        return self.function._load_item(self.call_id)
