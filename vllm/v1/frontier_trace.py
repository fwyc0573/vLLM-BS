# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-local host observations; worker and rank evidence is not yet collected."""

import json
import logging
import os
import socket
import sys
import time
import uuid
from functools import wraps
from pathlib import Path

logger = logging.getLogger(__name__)


class FrontierTrace:
    """Buffer host records until native shutdown, without controlling execution."""

    @classmethod
    def from_env(cls, engine_request_owner: int):
        """Read explicit clean/light run inputs from VLLM_FRONTIER_OBSERVER JSON."""
        try:
            raw = os.environ.get("VLLM_FRONTIER_OBSERVER")
            if raw is None:
                return None
            inputs = json.loads(raw)
            if inputs["mode"] == "clean":
                return None
            return cls(inputs, engine_request_owner)
        except Exception:
            logger.exception(
                "Frontier observer initialization failed; trace incomplete"
            )
            return None

    def __init__(self, inputs: dict, engine_request_owner: int):
        if inputs["mode"] != "light" or type(inputs["capacity_bytes"]) is not int:
            raise ValueError("Observer requires light mode and integer capacity_bytes")
        if inputs["capacity_bytes"] <= 0:
            raise ValueError("Observer capacity_bytes must be positive")
        self.capacity = inputs["capacity_bytes"]
        instance = uuid.uuid4().hex
        self.identity = {
            key: inputs[key] for key in ("run_id", "source_sha", "instrumentation_sha")
        }
        self.identity.update(process_instance=instance,
                             clock_domain=f"{instance}:monotonic", clock_unit="ns")
        self.manifest = {**self.identity, "kind": "manifest", "schema_version": 1,
                         "mode": "light", "capacity_bytes": self.capacity,
                         "node": socket.gethostname(), "pid": os.getpid(),
                         "engine_request_owner": engine_request_owner,
                         "coverage": "engine_transport_only",
                         "rank_inventory_verified": False, "observed_ranks": [],
                         "diagnostic_sampling": None}
        self.manifest.update({key: inputs[key] for key in
                              ("config_id", "replica_id", "role", "expected_ranks")})
        self.path = Path(inputs["output_dir"]) / f"{instance}.jsonl"
        self.records = bytearray()
        self.sequence = self.steps = self.drops = self.pending = self.count = 0
        self.error = self.flush_error = None
        self.closed = False
        self.shutdown_depth = 0

    def record(self, kind: str, scheduler_output):
        """Assign once at schedule; submit/consume read the retained object's ID."""
        try:
            self.sequence += 1
            if kind == "schedule":
                self.steps += 1
                scheduler_output.frontier_step_id = (
                    f"{self.identity['run_id']}:{self.identity['process_instance']}:"
                    f"{self.steps}"
                )
                self.pending += 1
            elif kind == "consume":
                self.pending -= 1
            record = {**self.identity, "kind": kind, "sequence": self.sequence,
                      "time_ns": time.monotonic_ns(),
                      "step_id": scheduler_output.frontier_step_id,
                      "total_num_scheduled_tokens":
                          scheduler_output.total_num_scheduled_tokens}
            if kind == "schedule":
                record["num_scheduled_tokens"] = scheduler_output.num_scheduled_tokens
            encoded = (json.dumps(record) + "\n").encode()
            if len(self.records) + len(encoded) > self.capacity:
                self.drops += 1
                if self.drops == 1:
                    logger.warning("Frontier observer buffer full; trace incomplete")
            else:
                self.records.extend(encoded)
                self.count += 1
        except Exception as error:
            self.error = type(error).__name__
            logger.exception("Frontier observer record failed; trace incomplete")

    def close(self, native_error=None):
        """Persist once; a missing/failed footer never establishes completeness."""
        if self.closed:
            return
        self.closed = True
        try:
            normal = native_error is None or (
                isinstance(native_error, SystemExit) and native_error.code in (None, 0)
            )
            footer = {**self.identity, "kind": "footer",
                      "final_sequence": self.sequence, "step_count": self.steps,
                      "record_count": self.count, "drop_count": self.drops,
                      "pending_steps": self.pending, "observer_error": self.error,
                      "flush_error": None, "normal_completion": normal,
                      "native_error": None if normal else type(native_error).__name__,
                      "engine_trace_complete":
                          normal and not (self.drops or self.pending or self.error),
                      "run_verified": False}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("xb") as stream:
                stream.write((json.dumps(self.manifest) + "\n").encode())
                stream.write(self.records)
                stream.write((json.dumps(footer) + "\n").encode())
        except Exception as error:
            self.flush_error = type(error).__name__
            logger.exception("Frontier observer flush failed; trace incomplete")

    @staticmethod
    def on_shutdown(shutdown):
        """Flush at the existing native teardown, retaining its return/exception."""
        @wraps(shutdown)
        def flush(engine, *args, **kwargs):
            trace = getattr(engine, "frontier_trace", None)
            if trace is not None:
                trace.shutdown_depth += 1
            error = sys.exc_info()[1]
            try:
                return shutdown(engine, *args, **kwargs)
            except BaseException as native_error:
                error = native_error
                raise
            finally:
                if trace is not None:
                    trace.shutdown_depth -= 1
                    if trace.shutdown_depth == 0:
                        try:
                            trace.close(error)
                        except Exception:
                            logger.exception(
                                "Frontier observer failed; trace incomplete"
                            )
        return flush
