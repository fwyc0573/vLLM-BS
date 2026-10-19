# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-local observations without controlling native execution."""

import json
import logging
import math
import os
import socket
import sys
import time
import uuid
import weakref
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from threading import RLock

logger = logging.getLogger(__name__)
_worker_call = ContextVar("frontier_worker_call", default=None)


def _log_info(message, *args):
    """Keep optional diagnostics from changing recorder or native outcomes."""
    try:
        logger.info(message, *args)
    except Exception:
        pass


class FrontierTrace:
    """Buffer observations until native shutdown, without controlling execution."""

    startup_order = (
        "post_distributed_baseline", "load_begin", "load_pre_exit", "load_return",
        "profile_begin", "profile_return", "graph_estimate_return", "kv_begin",
        "kv_return", "capture_begin", "capture_return", "warmup_return")

    @classmethod
    def from_env(cls, owner, *, worker=None, frontend=None):
        """Read explicit clean/light run inputs from VLLM_FRONTIER_OBSERVER JSON."""
        trace = None
        try:
            raw = os.environ.get("VLLM_FRONTIER_OBSERVER")
            if raw is None:
                return None
            inputs = json.loads(raw)
            if inputs["mode"] == "clean":
                return None
            trace = cls(inputs, owner if worker is None else
                        worker.parallel_config.data_parallel_index)
            if worker is not None:
                from vllm.distributed import parallel_state as groups
                world = groups.get_world_group()
                observed = dict(tp=groups.get_tp_group(), dp=groups.get_dp_group(),
                                pp=groups.get_pp_group())
                if groups._EP is not None:
                    observed["ep"] = groups.get_ep_group()
                trace.manifest.update(
                    coverage="worker_host_transport_only", run_verified=False,
                    runner_graph_execution=(
                        "zero_token_dummy_v2_capture_replay_unverified"),
                    global_rank=world.rank, observed_ranks=[world.rank],
                    world_ranks=list(world.ranks), worker_rank=worker.rank,
                    local_rank=worker.local_rank,
                    groups={name: {"ranks": list(group.ranks),
                                   "rank_in_group": group.rank_in_group}
                            for name, group in observed.items()},
                    sampling_parent_transport=("v2_unsupported" if
                        worker.use_v2_model_runner else "v1_retained_scheduler_output"))
            if frontend is not None:
                trace.manifest.update(
                    coverage="frontend_host_transport_only", engine_request_owner=None,
                    client_index=frontend.client_index, client_count=frontend.client_count,
                    managed_engine_ids=[engine.hex() for engine in frontend.core_engines],
                    managed_engine_ranks=list(frontend.engine_ranks_managed))
            _log_info(
                "Frontier observer initialized: path=%s process_instance=%s "
                "coverage=%s engine_request_owner=%s",
                os.path.abspath(trace.path), trace.identity["process_instance"],
                trace.manifest["coverage"], trace.manifest["engine_request_owner"])
            return trace
        except Exception:
            logger.exception(
                "Frontier observer initialization failed; trace incomplete: path=%s",
                None if trace is None else os.path.abspath(trace.path)
            )
            return None

    def __init__(self, inputs: dict, engine_request_owner: int | None):
        if inputs["mode"] != "light" or type(inputs["capacity_bytes"]) is not int:
            raise ValueError("Observer requires light mode and integer capacity_bytes")
        if inputs["capacity_bytes"] <= 0:
            raise ValueError("Observer capacity_bytes must be positive")
        self.startup_memory = inputs.get("startup_memory")
        if self.startup_memory is not None and (self.startup_memory != {
                "records": 12, "bytes": 65536} or any(
                type(value) is not int for value in self.startup_memory.values())):
            raise ValueError("Startup observation requires 12 records / 65536 bytes")
        self.startup_labels, self.startup_bytes = set(), 0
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
        host_clock = {"error": None}
        try:
            clock = time.get_clock_info("monotonic")
            host_clock.update(
                implementation=clock.implementation, monotonic=clock.monotonic,
                adjustable=clock.adjustable, resolution_seconds=clock.resolution)
            host_clock["boot_id"] = Path(
                "/proc/sys/kernel/random/boot_id").read_text().strip()
            host_clock["time_namespace"] = os.readlink("/proc/self/ns/time")
        except Exception as error:
            host_clock["error"] = type(error).__name__
        self.manifest["host_clock"] = host_clock
        self.path = Path(inputs["output_dir"]) / f"{instance}.jsonl"
        self.records = bytearray()
        self.sequence = self.steps = self.drops = self.pending = self.count = 0
        self.pending_scopes = self.missing_parents = self.worker_errors = 0
        self.pending_async_outputs = 0
        self.forward_events = {}
        self.device_timing_admitted = self.device_timing_completed = 0
        self.device_timing_failed = 0
        self.worker_error = None
        self.error = self.flush_error = None
        self.closed = False
        self.record_lock = RLock()
        self.shutdown_depth = 0
        self.nixl_sources = {}
        self.nixl_transfers = {}
        self.nixl_prepare_unobserved = False
        self.deferred_free_sources = {}

    def record(self, kind: str, scheduler_output=None, **fields):
        """Encode under one byte cap and return this record's retained sequence."""
        with self.record_lock:
            try:
                self.sequence += 1
                if kind == "schedule":
                    self.steps += 1
                    scheduler_output.frontier_step_id = (
                        f"{self.identity['run_id']}:"
                        f"{self.identity['process_instance']}:"
                        f"{self.steps}"
                    )
                    self.pending += 1
                elif kind == "consume":
                    self.pending -= 1
                record = {**self.identity, "kind": kind, "sequence": self.sequence,
                          "time_ns": time.monotonic_ns(), **fields}
                if scheduler_output is not None:
                    record.update(step_id=scheduler_output.frontier_step_id,
                                  total_num_scheduled_tokens=
                                      scheduler_output.total_num_scheduled_tokens)
                if kind == "schedule":
                    record["num_scheduled_tokens"] = (
                        scheduler_output.num_scheduled_tokens)
                encoded = (json.dumps(record) + "\n").encode()
                startup = kind == "startup_memory"
                if (len(self.records) + len(encoded) > self.capacity or
                        (startup and self.startup_bytes + len(encoded) >
                         self.startup_memory["bytes"])):
                    self.drops += 1
                    if self.drops == 1:
                        logger.warning(
                            "Frontier observer buffer full; trace incomplete")
                else:
                    self.records.extend(encoded)
                    self.startup_bytes += len(encoded) if startup else 0
                    self.count += 1
                    return record["sequence"]
            except Exception as error:
                self.error = type(error).__name__
                logger.exception("Frontier observer record failed; trace incomplete")

    @staticmethod
    def record_frontend(client, phase, *, request=None, request_id=None,
                        engine=None, **fields):
        """Observe the actual client snapshot and ownership without rerouting."""
        trace = getattr(client, "frontier_trace", None)
        if trace is None:
            return
        try:
            if request is not None:
                request_id = request.request_id
                fields["requested_rank"] = request.data_parallel_rank
            trace.record("frontend", parent_id=None, phase=phase,
                request_id=request_id, selected_engine_id=(
                    engine.hex() if engine is not None else None),
                engine_ids=[value.hex() for value in client.core_engines],
                engine_ranks=list(client.engine_ranks_managed),
                load_counts=[list(value) for value in client.lb_engines],
                inflight_counts=[client.engine_inflight[value]
                                 for value in client.core_engines],
                scan_start=client.eng_start_index, client_index=client.client_index,
                client_count=client.client_count, current_wave=client.current_wave,
                engines_running=client.engines_running, **fields)
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier frontend observation failed: %s", trace.error)

    @staticmethod
    def record_scheduler_request(scheduler, phase, request, **fields):
        """Observe request state without assigning an unavailable output parent."""
        trace = getattr(scheduler, "frontier_trace", None)
        if trace is None:
            return
        try:
            pool = scheduler.kv_cache_manager.block_pool
            params = request.kv_transfer_params or {}
            if phase == "request_free_begin" or (
                    phase == "remote_reservation" and fields["new_blocks"] is not None):
                blocks = scheduler.kv_cache_manager.get_blocks(request.request_id)
                fields.update(
                    block_ids=[[b.block_id for b in group] for group in blocks.blocks],
                    block_ref_counts=[[b.ref_cnt for b in group]
                                      for group in blocks.blocks])
            if "new_blocks" in fields:
                blocks = fields.pop("new_blocks")
                fields.update(allocated=blocks is not None, new_block_ids=(
                    [[block.block_id for block in group] for group in blocks.blocks]
                    if blocks is not None else None))
            return trace.record(
                "scheduler_request", phase=phase, parent_id=None,
                request_id=request.request_id, request_status=request.status.name,
                local_engine_id=getattr(scheduler.connector, "engine_id", None),
                remote_engine_id=params.get("remote_engine_id"),
                remote_request_id=params.get("remote_request_id"),
                num_computed_tokens=request.num_computed_tokens,
                sched_step_seq=scheduler.sched_step_seq,
                processed_step_seq=scheduler.processed_step_seq,
                num_gpu_blocks=pool.num_gpu_blocks,
                free_blocks=pool.free_block_queue.num_free_blocks, **fields)
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier scheduler observation failed: %s", trace.error)

    @staticmethod
    def record_deferred_free(scheduler, blocks, fence, *, request=None):
        """Join the actual native list from a retained enqueue to its return."""
        trace = getattr(scheduler, "frontier_trace", None)
        if trace is None:
            return
        try:
            with trace.record_lock:
                key = id(blocks)
                entry = trace.deferred_free_sources.pop(key, None)
                pool = scheduler.kv_cache_manager.block_pool
                sequence = trace.record(
                    "scheduler_blocks", parent_id=None,
                    phase="deferred" if request is not None else "returned",
                    request_id=request.request_id if request is not None else
                        entry[1] if entry is not None else None,
                    enqueue_sequence=entry[2] if entry is not None else None,
                    block_list_id=key, fence_seq=fence,
                    block_ids=[b.block_id for b in blocks],
                    block_ref_counts=[b.ref_cnt for b in blocks],
                    sched_step_seq=scheduler.sched_step_seq,
                    processed_step_seq=scheduler.processed_step_seq,
                    local_engine_id=getattr(scheduler.connector, "engine_id", None),
                    num_gpu_blocks=pool.num_gpu_blocks,
                    free_blocks=pool.free_block_queue.num_free_blocks)
                if request is not None and sequence is not None:
                    trace.deferred_free_sources[key] = (
                        blocks, request.request_id, sequence)
        except Exception as error:
            trace.deferred_free_sources.pop(id(blocks), None)
            trace.error = type(error).__name__
            _log_info("Frontier deferred-free observation failed: %s", trace.error)

    @staticmethod
    def begin_forward(runner, scheduler_output):
        """Admit a source-parented stream interval before allocating its events."""
        trace = getattr(runner, "frontier_trace", None)
        if trace is None:
            return None
        forward_id = None
        try:
            context = _worker_call.get()
            if (context is None or context[0] is not trace
                    or context[1] is not scheduler_output or context[3] is None
                    or scheduler_output.total_num_scheduled_tokens <= 0):
                return None
            with trace.record_lock:
                fields = dict(step_id=context[3], parent_id=context[3],
                              scope_id=context[2], execute_scope_id=context[2],
                              total_num_scheduled_tokens=
                                  scheduler_output.total_num_scheduled_tokens)
                forward_id = trace.record("runner_forward_begin", **fields)
                if forward_id is None:
                    return None
                trace.device_timing_admitted += 1
                import torch
                stream = torch.cuda.current_stream()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                fields.update(forward_id=forward_id, device=str(stream.device),
                              stream_id=stream.cuda_stream,
                              forward_start_record_host_ns=time.monotonic_ns())
                start.record(stream)
                trace.forward_events[forward_id] = dict(
                    start=start, end=end, stream=stream, fields=fields, ended=False)
                scheduler_output._frontier_forward_source = (
                    trace, forward_id, context[2], context[3])
                fields["model_forward_call_host_ns"] = time.monotonic_ns()
                return trace, forward_id
        except Exception as error:
            trace._forward_error(forward_id, error)

    def _forward_error(self, forward_id, error):
        with self.record_lock:
            self.forward_events.pop(forward_id, None)
            self.device_timing_failed += 1
            self.error = type(error).__name__
            _log_info("Frontier forward timing failed; trace incomplete: %s",
                      type(error).__name__)

    @staticmethod
    def end_forward(source):
        """Record the normal forward return on its original stream, without waiting."""
        if source is None:
            return
        trace, forward_id = source
        try:
            model_forward_return_host_ns = time.monotonic_ns()
            with trace.record_lock:
                pair = trace.forward_events[forward_id]
                pair["fields"]["model_forward_return_host_ns"] = (
                    model_forward_return_host_ns)
                pair["end"].record(pair["stream"])
                pair["fields"]["forward_end_record_host_ns"] = time.monotonic_ns()
                pair["ended"] = True
        except Exception as error:
            trace._forward_error(forward_id, error)

    def collect_forward_events(self, forward_id=None, *, completion="event_query"):
        """Query each retained pair once without waiting for incomplete forwards."""
        with self.record_lock:
            selected = (list(self.forward_events) if forward_id is None
                        else [forward_id])
            for current in selected:
                pair = self.forward_events.get(current)
                if pair is None:
                    continue
                try:
                    if not pair["ended"] or not pair["end"].query():
                        continue
                    elapsed = pair["start"].elapsed_time(pair["end"])
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise ValueError("Invalid forward CUDA interval")
                    retained = self.record("runner_forward_device", **pair["fields"],
                        forward_device_ms=elapsed, measurement="cuda_event_elapsed",
                        completion=completion)
                    if retained is None:
                        raise ValueError("Forward device record not retained")
                    self.device_timing_completed += 1
                    del self.forward_events[current]
                except Exception as error:
                    self._forward_error(current, error)

    @staticmethod
    def record_batch_queue(core, phase, scheduler_output=None, **fields):
        """Observe the native deque, oldest first, without polling its futures.

        A returned sequence identifies a retained observation. Wait boundaries
        describe the existing host Future.result call, not device completion.
        """
        trace = core.frontier_trace
        if trace is None:
            return None
        try:
            queue = core.batch_queue
            queued_step_ids = [getattr(item[1], "frontier_step_id", None)
                               for item in reversed(queue)]
            return trace.record("engine_batch_queue", scheduler_output, phase=phase,
                         queue_capacity=core.batch_queue_size,
                         queue_occupancy=len(queue), queued_step_ids=queued_step_ids,
                         **fields)
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier batch queue observation failed; trace incomplete: %s",
                      type(error).__name__)
            return None

    @staticmethod
    def startup_snapshot(snapshot):
        return {key: getattr(snapshot, key) for key in (
            "torch_peak", "torch_allocated", "free_memory", "total_memory",
            "cuda_memory", "torch_memory", "non_torch_memory", "timestamp")}

    @staticmethod
    def record_startup(owner, label, *, counters=False, **fields):
        """Retain native startup accounting; deferred fields stay inside isolation."""
        trace = getattr(owner, "frontier_trace", None)
        if trace is None or not trace.startup_memory:
            return
        try:
            ordinal = trace.startup_order.index(label) + 1
            if label in trace.startup_labels:
                raise ValueError("Duplicate startup boundary")
            trace.startup_labels.add(label)
            fields = {key: value() for key, value in fields.items()}
            if "kv_cache" in fields:
                config = fields.pop("kv_cache")
                packed = False
                backing = 0
                for tensor in config.kv_cache_tensors:
                    if tensor.block_stride <= 0 or not packed:
                        backing += tensor.size
                    packed |= tensor.block_stride > 0
                fields.update(num_blocks=config.num_blocks, backing_bytes=backing)
            if label in ("kv_return", "capture_begin", "capture_return",
                         "warmup_return"):
                from vllm.v1.worker.workspace import current_workspace_manager
                workspace = current_workspace_manager()
                fields.update(workspace_bytes=workspace._workspace_size_bytes(
                    workspace._current_workspaces[0]),
                    workspace_locked=workspace.is_locked())
            if counters:
                import torch
                stats = torch.accelerator.memory_stats(owner.device)
                fields["allocator"] = {key: stats[key] for key in (
                    "allocated_bytes.all.current", "allocated_bytes.all.peak",
                    "reserved_bytes.all.current", "reserved_bytes.all.peak")}
            semantics = ("combined_load_window_peak" if label == "load_pre_exit"
                else "native_profile_window_accounting" if label == "profile_return"
                else "estimate_and_budget" if label == "graph_estimate_return"
                else "native_accounting_and_capacity; counters_are_cumulative")
            trace.record("startup_memory", label=label, ordinal=ordinal,
                         semantics=semantics, **fields)
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier startup observation failed; trace incomplete")

    def close(self, native_error=None):
        """Persist once; a missing/failed footer never establishes completeness."""
        with self.record_lock:
            if self.closed:
                return
            self.closed = True
            operation = "footer"
            try:
                self.collect_forward_events()
                _log_info(
                    "Frontier observer close started: path=%s process_instance=%s "
                    "native_error=%s", os.path.abspath(self.path),
                    self.identity["process_instance"],
                    None if native_error is None else type(native_error).__name__)
                normal = native_error is None or (
                    isinstance(native_error, SystemExit)
                    and native_error.code in (None, 0)
                )
                footer = {**self.identity, "kind": "footer",
                          "final_sequence": self.sequence, "step_count": self.steps,
                          "record_count": self.count, "drop_count": self.drops,
                          "pending_steps": self.pending, "observer_error": self.error,
                          "flush_error": None, "normal_completion": normal,
                          "native_error": None if normal else
                              type(native_error).__name__,
                          "engine_trace_complete":
                              normal and not (self.drops or self.pending or self.error
                                              or self.deferred_free_sources),
                          "pending_deferred_frees": len(self.deferred_free_sources),
                          "run_verified": False}
                if self.manifest["coverage"] == "frontend_host_transport_only":
                    footer.pop("engine_trace_complete")
                    footer["frontend_trace_incomplete"] = not normal or bool(
                        self.drops or self.error)
                if self.manifest["coverage"] == "worker_host_transport_only":
                    footer.pop("engine_trace_complete")
                    footer.update(
                        nixl_pending_valid_count=sum(value is not None for value in
                                                     self.nixl_transfers.values()),
                        nixl_pending_unresolved_count=sum(value is None for value in
                                                          self.nixl_transfers.values()),
                        nixl_prepare_unobserved=self.nixl_prepare_unobserved,
                        pending_scopes=self.pending_scopes,
                        pending_async_outputs=self.pending_async_outputs,
                        device_timing_admitted=self.device_timing_admitted,
                        device_timing_completed=self.device_timing_completed,
                        device_timing_failed=self.device_timing_failed,
                        pending_device_timings=len(self.forward_events),
                        device_timing_incomplete=bool(self.forward_events
                            or self.device_timing_failed or self.drops or self.error),
                                  missing_parent_count=self.missing_parents,
                                  native_call_error_count=self.worker_errors,
                                  native_call_error=self.worker_error,
                                  host_evidence_incomplete=not normal or bool(
                                      self.drops or self.error or self.pending_scopes
                                      or self.pending_async_outputs
                                      or self.missing_parents or self.worker_errors
                                      or self.manifest["sampling_parent_transport"] ==
                                      "v2_unsupported"))
                operation = "mkdir"
                self.path.parent.mkdir(parents=True, exist_ok=True)
                operation = "open"
                with self.path.open("xb") as stream:
                    operation = "write"
                    stream.write((json.dumps(self.manifest) + "\n").encode())
                    stream.write(self.records)
                    stream.write((json.dumps(footer) + "\n").encode())
                    operation = "file_close"
                _log_info(
                    "Frontier observer persisted: path=%s process_instance=%s",
                    os.path.abspath(self.path), self.identity["process_instance"])
            except Exception as error:
                self.flush_error = type(error).__name__
                logger.exception(
                    "Frontier observer flush failed; trace incomplete: path=%s "
                    "process_instance=%s operation=%s", os.path.abspath(self.path),
                    self.identity["process_instance"], operation)

    @staticmethod
    def record_runner_batch(runner, scheduler_output, deferred_state_corrections_fn):
        """Record host input counts; never resolve deferred or device corrections."""
        trace = getattr(runner, "frontier_trace", None)
        if trace is None:
            return
        try:
            parent = scheduler_output.frontier_step_id
            if parent is None:
                trace.missing_parents += 1
            batch = runner.input_batch
            unknown = None
            if deferred_state_corrections_fn is not None:
                unknown = "deferred_state_corrections"
            elif runner.use_async_spec_decode and batch.prev_req_id_to_index:
                unknown = "gpu_corrected_indices"
            requests = []
            for index, request_id in enumerate(batch.req_ids):
                count = int(scheduler_output.num_scheduled_tokens[request_id])
                prefill = decode = None
                phase = "unknown"
                if unknown is None:
                    remaining = (int(batch.num_prompt_tokens[index])
                                 - int(batch.num_computed_tokens_cpu[index]))
                    prefill = min(count, max(0, remaining))
                    decode = count - prefill
                    phase = "decode" if prefill == 0 else (
                        "prefill" if decode == 0 else "mixed")
                requests.append(dict(request_id=request_id, num_scheduled_tokens=count,
                                     phase=phase, prefill_input_tokens=prefill,
                                     decode_input_tokens=decode))
            trace.record("runner_batch", scheduler_output, parent_id=parent,
                         num_tokens_unpadded=
                             scheduler_output.total_num_scheduled_tokens,
                         requests=requests, phase_unknown_reason=unknown)
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier runner batch failed; trace incomplete")

    @staticmethod
    def record_runner_dispatch(runner, scheduler_output, cudagraph_mode, batch_desc,
                               num_reqs_padded, should_ubatch, has_encoder_input,
                               *, dummy_tokens=None, dummy_flags=None,
                               dp_padding_returned=None):
        """Record final host dispatch, not graph capture, replay or completion."""
        trace = getattr(runner, "frontier_trace", None)
        if trace is None:
            return
        try:
            parent = (scheduler_output.frontier_step_id
                      if scheduler_output is not None else None)
            if parent is None:
                trace.missing_parents += 1
            descriptor = {key: getattr(batch_desc, key) for key in (
                "num_tokens", "num_reqs", "uniform", "has_lora", "num_active_loras")}
            fields = {}
            kind = "runner_graph_dispatch"
            if dummy_tokens is not None:
                kind = "runner_dummy_dispatch"
                fields.update(dummy_tokens=dummy_tokens, dummy_flags=dummy_flags,
                              num_tokens_unpadded=sum(dummy_tokens))
            if dp_padding_returned is not None:
                fields["dp_coordination"] = dict(
                    returned=dp_padding_returned, collective_identity="unknown",
                    peer_token_counts="unobserved",
                    pre_sync_local_mode_and_padding="unobserved")
            trace.record(kind, scheduler_output, parent_id=parent,
                         cudagraph_mode=cudagraph_mode.name,
                         batch_descriptor=descriptor,
                         num_tokens_padded=batch_desc.num_tokens,
                         num_reqs_padded=num_reqs_padded, should_ubatch=should_ubatch,
                         has_encoder_input=has_encoder_input, graph_execution="unknown",
                         **fields)
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier runner dispatch failed; trace incomplete")

    @staticmethod
    def record_graph_execution(cudagraph_mode, batch_descriptor, execution):
        """Observe an actual wrapper host return, without device completion."""
        context = _worker_call.get()
        if context is None:
            return
        trace, scheduler_output, scope, parent = context
        try:
            descriptor = {key: getattr(batch_descriptor, key) for key in (
                "num_tokens", "num_reqs", "uniform", "has_lora", "num_active_loras")}
            trace.record("runner_graph_execution", scheduler_output,
                         scope_id=scope, parent_id=parent,
                         cudagraph_mode=cudagraph_mode.name,
                         batch_descriptor=descriptor, graph_execution=execution,
                         completion="host_return")
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier graph observation failed; trace incomplete: %s",
                      type(error).__name__)

    @staticmethod
    def record_runner_sample_return(runner, scheduler_output):
        """Observe native sampling return using its retained forward identity."""
        trace = getattr(runner, "frontier_trace", None)
        if trace is None:
            return
        try:
            sample_return_host_ns = time.monotonic_ns()
            context = _worker_call.get()
            forward = getattr(scheduler_output, "_frontier_forward_source", None)
            if context is None or forward is None:
                return
            if (context[0] is not trace or context[1] is not scheduler_output
                    or forward[0] is not trace or forward[3] != context[3]):
                raise ValueError("Sampling/forward source mismatch")
            trace.record("runner_sample_return", step_id=context[3],
                         parent_id=context[3], scope_id=context[2],
                         forward_id=forward[1], forward_scope_id=forward[2],
                         total_num_scheduled_tokens=
                             scheduler_output.total_num_scheduled_tokens,
                         sample_return_host_ns=sample_return_host_ns,
                         completion="sample_context_return")
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier sampling observation failed; trace incomplete: %s",
                      type(error).__name__)

    @staticmethod
    def bind_async_output(output):
        """Carry creation identity to the native output-copy thread."""
        context = _worker_call.get()
        if context is None:
            return
        trace, scheduler_output, scope, parent = context
        try:
            with trace.record_lock:
                fields = dict(step_id=parent, parent_id=parent, scope_id=scope)
                if scheduler_output is not None:
                    fields["total_num_scheduled_tokens"] = (
                        scheduler_output.total_num_scheduled_tokens)
                    forward = getattr(
                        scheduler_output, "_frontier_forward_source", None)
                    if forward is not None:
                        if forward[0] is not trace or forward[3] != parent:
                            raise ValueError("Forward/output source mismatch")
                        fields.update(forward_id=forward[1],
                                      forward_scope_id=forward[2])
                output._frontier_output_source = (trace, fields)
                trace.pending_async_outputs += 1
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier output association failed; trace incomplete: %s",
                      type(error).__name__)

    @staticmethod
    def record_async_output(output, phase):
        """Distinguish existing copy-sync return from completed host conversion."""
        source = getattr(output, "_frontier_output_source", None)
        if source is None:
            return
        trace, fields = source
        try:
            host_ns = time.monotonic_ns()
            with trace.record_lock:
                sequence = trace.record(f"runner_async_output_{phase}", **fields,
                    **{f"output_{phase}_host_ns": host_ns},
                    completion=("ready_event_synchronize_return" if phase == "ready"
                                else "get_output_return"))
                if phase == "ready" and sequence is not None:
                    trace.pending_async_outputs -= 1
                if phase == "ready" and "forward_id" in fields:
                    trace.collect_forward_events(fields["forward_id"],
                        completion="ready_event_synchronize_return_and_event_query")
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier output observation failed; trace incomplete: %s",
                      type(error).__name__)

    @staticmethod
    def record_runner_skip(runner, scheduler_output, reason):
        """Record native early exits without inventing dispatch or padding."""
        trace = getattr(runner, "frontier_trace", None)
        if trace is None:
            return
        try:
            parent = scheduler_output.frontier_step_id
            if parent is None:
                trace.missing_parents += 1
            trace.record("runner_skip", scheduler_output, parent_id=parent,
                         reason=reason)
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier runner skip failed; trace incomplete")

    @staticmethod
    def attach_nixl_trace(worker):
        """Share the worker recorder only with the native pull connector worker."""
        trace = getattr(worker, "frontier_trace", None)
        if trace is None:
            return
        try:
            from vllm.distributed.kv_transfer import (
                get_kv_transfer_group, has_kv_transfer_group,
            )
            if not has_kv_transfer_group():
                return
            connector = get_kv_transfer_group()
            loaded = sys.modules.get(
                "vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector")
            if loaded is not None and isinstance(connector, loaded.NixlPullConnector):
                connector.connector_worker.frontier_trace = trace
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier NIXL binding failed; trace incomplete")

    def _nixl_source(self, obj):
        entry = self.nixl_sources.get(id(obj))
        if entry is not None and entry[0]() is obj and entry[1] is not None:
            return dict(entry[1], **{entry[2]: entry[3]})
        return {}

    def _record_nixl_source(self, obj, kind, fields, sequence_field):
        reference = weakref.ref(obj)
        entry = self.nixl_sources.get(id(obj))
        if entry is not None and entry[0]() is obj:
            if entry[1] == fields:
                return
            self.nixl_sources[id(obj)] = (reference, None, sequence_field, None)
            raise ValueError("Conflicting native object source")
        sequence = self.record(kind, **fields)
        if sequence is not None:
            self.nixl_sources[id(obj)] = (reference, fields, sequence_field,
                                         sequence)

    @staticmethod
    def bind_nixl_source(connector, scheduler_output):
        """Associate each actual receive object with its original scheduler source."""
        worker = getattr(connector, "connector_worker", None)
        trace = getattr(worker, "frontier_trace", None)
        if trace is None:
            return
        try:
            parent = scheduler_output.frontier_step_id
            receives = scheduler_output.kv_connector_metadata.reqs_to_recv
            for request_id, meta in receives.items():
                if parent is None:
                    trace.missing_parents += 1
                fields = dict(source_step_id=parent, request_id=request_id,
                              local_engine_id=worker.engine_id,
                              remote_request_id=meta.remote.request_id,
                              remote_engine_id=meta.remote.engine_id)
                trace._record_nixl_source(meta, "nixl_receive_source", fields,
                                          "receive_sequence")
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier NIXL source failed; trace incomplete")

    @staticmethod
    def record_nixl_read_source(worker, meta, read_spec):
        """Associate the actual READ object, including delayed-handshake sources."""
        trace = getattr(worker, "frontier_trace", None)
        if trace is None:
            return
        try:
            source = trace._nixl_source(meta)
            if not source:
                trace.missing_parents += 1
            trace._record_nixl_source(read_spec, "nixl_read_source", source,
                                      "read_sequence")
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier NIXL READ source failed; trace incomplete")

    def _record_nixl_transfer(self, kind, phase, worker, request_id, handle,
                               source=None, **fields):
        with self.record_lock:
            key = (worker.engine_id, handle)
            preparing = (phase == "prepare_return" and handle is not None
                         and fields["native_error"] is None)
            unobserved = self.nixl_prepare_unobserved
            self.nixl_prepare_unobserved |= preparing
            present = key in self.nixl_transfers
            entry = self.nixl_transfers.get(key)
            if present:
                self.nixl_transfers[key] = None
            if kind == "nixl_read":
                source = self._nixl_source(source)
                consistent = all(source.get(name) is not None for name in (
                    "source_step_id", "receive_sequence", "read_sequence")) and all(
                        source.get(name) == value for name, value in dict(
                            local_engine_id=worker.engine_id, request_id=request_id,
                            remote_request_id=fields["remote_request_id"],
                            remote_engine_id=fields["remote_engine_id"]).items())
                if not consistent or (entry is not None and any(
                        entry[name] != value for name, value in source.items())):
                    entry = None
                if phase == "prepare_return":
                    if present:
                        self.error = "ValueError"
                        entry = None
                    elif consistent and preparing and not unobserved:
                        entry = dict(source, prepare_sequence=self.sequence + 1,
                            handle_incarnation=f"{self.identity['run_id']}:"
                                f"{self.identity['process_instance']}:"
                                f"{self.sequence + 1}")
                source = source if consistent else {}
                fields.update(
                    local_block_counts=[len(group) for group in
                                        fields.pop("local_blocks")],
                    remote_block_counts=[len(group) for group in
                                         fields.pop("remote_blocks")],
                    descriptor_shapes=[list(fields.pop("local_descs").shape),
                                       list(fields.pop("remote_descs").shape)])
            else:
                if entry is not None and entry["request_id"] != request_id:
                    self.error = "ValueError"
                    entry = None
                source = entry or {}
            fields.update(source, local_engine_id=worker.engine_id,
                          request_id=request_id,
                          source_step_id=source.get("source_step_id"),
                          receive_sequence=source.get("receive_sequence"),
                          read_sequence=source.get("read_sequence"),
                          source_status=("observed" if source.get("source_step_id")
                                         is not None else "unknown"),
                          prepare_sequence=entry["prepare_sequence"] if entry else None,
                          handle_incarnation=entry["handle_incarnation"] if entry
                          else "unknown")
            # The row's process_instance scopes this Python object identity.
            sequence = self.record(kind, parent_id=None, phase=phase,
                native_handle_object_id=None if handle is None else id(handle),
                **fields)
            if preparing and sequence is not None:
                self.nixl_prepare_unobserved = unobserved
                self.nixl_transfers[key] = None
            if entry is not None and sequence is not None:
                if phase == "release_return":
                    if fields["native_error"] is None:
                        self.nixl_transfers.pop(key)
                elif phase != "failure_cleanup_begin":
                    self.nixl_transfers[key] = entry

    @staticmethod
    def record_nixl_read(worker, phase, request_id, remote_request_id,
                         remote_engine_id, remote_rank, local_blocks, remote_blocks,
                         local_descs, remote_descs, handle, native_error=None,
                         *, read_spec=None):
        """Record native READ host boundaries without causal or device claims."""
        trace = getattr(worker, "frontier_trace", None)
        if trace is None:
            return
        try:
            trace.missing_parents += 1
            trace._record_nixl_transfer("nixl_read", phase, worker, request_id,
                         handle, read_spec,
                         remote_request_id=remote_request_id,
                         remote_engine_id=remote_engine_id, remote_rank=remote_rank,
                         local_blocks=local_blocks, remote_blocks=remote_blocks,
                         local_descs=local_descs, remote_descs=remote_descs,
                         native_error=native_error, device_completion="unobserved")
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier NIXL observation failed; trace incomplete")

    @staticmethod
    def record_nixl_send(worker, phase, request_id, **fields):
        """Distinguish actual P notifications from native lease expiry."""
        trace = getattr(worker, "frontier_trace", None)
        if trace is None:
            return
        try:
            trace.missing_parents += 1
            trace.record("nixl_send", parent_id=None, phase=phase,
                         request_id=request_id, local_engine_id=worker.engine_id,
                         tp_rank=worker.tp_rank, producer_tp_size=worker.world_size,
                         **fields)
        except Exception as error:
            trace.error = type(error).__name__
            _log_info("Frontier P notification observation failed: %s", trace.error)

    @staticmethod
    def record_nixl_completion(worker, phase, request_id, handle,
                               *, native_state=None, native_error=None, failed=None):
        """Record native DONE or receive reporting, not device/scheduler readiness."""
        trace = getattr(worker, "frontier_trace", None)
        if trace is None:
            return
        try:
            trace.missing_parents += 1
            trace._record_nixl_transfer("nixl_completion", phase, worker, request_id,
                         handle, native_state=native_state, native_error=native_error,
                         failed=failed, device_completion="unobserved",
                         scheduler_readiness="unobserved")
        except Exception as error:
            trace.error = type(error).__name__
            logger.exception("Frontier NIXL completion failed; trace incomplete")

    @staticmethod
    def on_worker_call(native):
        """Observe host entry/return; never resolve the native return object."""
        @wraps(native)
        def observe(worker, *args, **kwargs):
            trace = getattr(worker, "frontier_trace", None)
            if trace is None:
                return native(worker, *args, **kwargs)
            with trace.record_lock:
                scheduler_output = parent = scope = error = None
                try:
                    trace.collect_forward_events()
                    scope = trace.sequence + 1
                    trace.pending_scopes += 1
                    if native.__name__ == "execute_model":
                        scheduler_output = (
                            args[0] if args else kwargs.get("scheduler_output")
                        )
                    elif native.__name__ == "sample_tokens":
                        scheduler_output = getattr(
                            getattr(worker.model_runner, "execute_model_state", None),
                            "scheduler_output", None)
                    parent = getattr(scheduler_output, "frontier_step_id", None)
                    if parent is None:
                        trace.missing_parents += 1
                    trace.record("worker_begin", scheduler_output,
                                 method=native.__name__,
                                 scope_id=scope, parent_id=parent)
                except Exception as observer_error:
                    trace.error = type(observer_error).__name__
                    logger.exception(
                        "Frontier observer preparation failed; trace incomplete"
                    )
            context_token = _worker_call.set((trace, scheduler_output, scope, parent))
            try:
                return native(worker, *args, **kwargs)
            except BaseException as native_error:
                error = type(native_error).__name__
                trace.worker_errors += 1
                trace.worker_error = error
                raise
            finally:
                with trace.record_lock:
                    try:
                        sequence = trace.record("worker_end", scheduler_output,
                                     method=native.__name__,
                                     scope_id=scope, parent_id=parent,
                                     native_error=error,
                                     completion="method_return" if error is None
                                     else "method_error")
                        if sequence is not None and scope is not None:
                            trace.pending_scopes -= 1
                    except Exception as observer_error:
                        trace.error = type(observer_error).__name__
                        logger.exception(
                            "Frontier observer end failed; trace incomplete")
                    finally:
                        _worker_call.reset(context_token)
        return observe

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
