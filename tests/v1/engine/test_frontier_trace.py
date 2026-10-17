# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

source = Path(__file__).parents[3] / "vllm/v1/frontier_trace.py"
spec = importlib.util.spec_from_file_location("frontier_trace", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestFrontierTrace(unittest.TestCase):
    def test_retained_identity_never_implies_rank_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = dict(mode="light", capacity_bytes=10000, output_dir=directory,
                          run_id="r", source_sha="s", instrumentation_sha="i",
                          config_id="c", replica_id="p", role="decode", expected_ranks=[0])
            trace = module.FrontierTrace(inputs, 0)
            outputs = [SimpleNamespace(frontier_step_id=None,
                total_num_scheduled_tokens=1, num_scheduled_tokens={"r": 1}) for _ in (0, 1)]
            for kind, index in (("schedule", 0), ("schedule", 1), ("consume", 0)):
                trace.record(kind, outputs[index])
            trace.close()
            rows = list(map(json.loads, trace.path.read_text().splitlines()))
            self.assertEqual(rows[1]["step_id"], rows[3]["step_id"])
            self.assertFalse(rows[-1]["engine_trace_complete"] or rows[-1]["run_verified"])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.inputs = dict(mode="light", capacity_bytes=10000,
                           output_dir=directory.name, run_id="r", source_sha="s",
                           instrumentation_sha="i", config_id="c", replica_id="p",
                           role="decode", expected_ranks=[8])

    def worker_trace(self):
        trace = module.FrontierTrace(self.inputs, 1)
        trace.manifest.update(coverage="worker_host_transport_only",
                              sampling_parent_transport="v1_retained_scheduler_output")
        return trace

    def test_clean_reads_no_worker_state_and_light_records_only_local_membership(self):
        for raw in (None, json.dumps(dict(mode="clean"))):
            with patch.dict(module.os.environ, {}, clear=True):
                if raw is not None:
                    module.os.environ["VLLM_FRONTIER_OBSERVER"] = raw
                self.assertIsNone(module.FrontierTrace.from_env(None, worker=object()))
        group = SimpleNamespace(rank=8, ranks=[8, 9], rank_in_group=0)
        for ep in (group, None):
            groups = SimpleNamespace(_EP=ep, **{f"get_{name}_group": lambda: group
                                     for name in ("world", "tp", "dp", "pp")})
            groups.get_ep_group = lambda: self.assertIsNotNone(ep) or group
            worker = SimpleNamespace(rank=0, local_rank=0,
                use_v2_model_runner=ep is None,
                parallel_config=SimpleNamespace(data_parallel_index=1,
                                                enable_expert_parallel=True))
            with patch.dict(module.os.environ,
                            VLLM_FRONTIER_OBSERVER=json.dumps(self.inputs)), \
                 patch.dict("sys.modules", {"vllm.distributed":
                                           SimpleNamespace(parallel_state=groups)}):
                trace = module.FrontierTrace.from_env(None, worker=worker)
            self.assertEqual((trace.manifest["global_rank"],
                              trace.manifest["worker_rank"]), (8, 0))
            trace.close()
            footer = json.loads(trace.path.read_text().splitlines()[-1])
            self.assertEqual(footer["host_evidence_incomplete"], ep is None)

    def test_sample_retains_parent_before_native_clears_state(self):
        trace = self.worker_trace()
        parent = SimpleNamespace(frontier_step_id="original",
                                 total_num_scheduled_tokens=1)
        result = object()
        worker = SimpleNamespace(frontier_trace=trace, model_runner=SimpleNamespace())
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            worker.model_runner.execute_model_state = SimpleNamespace(
                scheduler_output=scheduler_output)
            return result
        @module.FrontierTrace.on_worker_call
        def sample_tokens(worker):
            worker.model_runner.execute_model_state = None
            return result
        self.assertIs(execute_model(worker, parent), result)
        self.assertIs(sample_tokens(worker), result)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([r["parent_id"] for r in rows[1:-1]], ["original"] * 4)
        self.assertEqual([r["scope_id"] for r in rows[1:-1]], [1, 1, 3, 3])
        self.assertNotIn("engine_trace_complete", rows[-1])
        self.assertFalse(rows[-1]["host_evidence_incomplete"])

    def test_native_error_identity_survives_and_is_not_erased_by_normal_shutdown(self):
        trace = self.worker_trace()
        failure = SystemExit(7)
        worker = SimpleNamespace(frontier_trace=trace, model_runner=SimpleNamespace())
        @module.FrontierTrace.on_worker_call
        def sample_tokens(worker):
            raise failure
        with self.assertRaises(SystemExit) as raised:
            sample_tokens(worker)
        self.assertIs(raised.exception, failure)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["native_call_error_count"], 1)

    def test_runner_host_phase_and_dispatch_do_not_claim_graph_execution(self):
        trace = self.worker_trace()
        runner = SimpleNamespace(frontier_trace=trace, use_async_spec_decode=False,
            input_batch=SimpleNamespace(num_reqs=3, req_ids=["p", "d", "m"],
                num_prompt_tokens=[8, 8, 8], num_computed_tokens_cpu=[3, 8, 7],
                prev_req_id_to_index=None))
        parent = SimpleNamespace(frontier_step_id="current",
            total_num_scheduled_tokens=7, num_scheduled_tokens={"p": 3, "d": 2, "m": 2})
        module.FrontierTrace.record_runner_batch(runner, parent, None)
        descriptor = SimpleNamespace(num_tokens=8, num_reqs=None, uniform=False,
                                    has_lora=False, num_active_loras=0)
        module.FrontierTrace.record_runner_dispatch(
            runner, parent, SimpleNamespace(name="PIECEWISE"), descriptor, 3, False,
            False)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual(rows[1]["step_id"], "current")
        self.assertEqual([r["phase"] for r in rows[1]["requests"]],
                         ["prefill", "decode", "mixed"])
        self.assertEqual([(r["prefill_input_tokens"], r["decode_input_tokens"])
                          for r in rows[1]["requests"]], [(3, 0), (0, 2), (1, 1)])
        self.assertEqual((rows[2]["cudagraph_mode"], rows[2]["num_tokens_padded"],
                          rows[2]["graph_execution"]), ("PIECEWISE", 8, "unknown"))

    def test_runner_clean_reads_nothing_and_pending_phase_stays_unknown(self):
        cls = module.FrontierTrace
        clean = SimpleNamespace(frontier_trace=None)
        cls.record_runner_batch(clean, object(), object())
        cls.record_runner_dispatch(clean, object(), object(), object(), 0, False, False)
        cls.record_runner_skip(clean, object(), "zero_tokens")
        trace = self.worker_trace()
        parent = SimpleNamespace(frontier_step_id="current",
            total_num_scheduled_tokens=1, num_scheduled_tokens={"r": 1})
        runner = SimpleNamespace(frontier_trace=trace, use_async_spec_decode=False,
            input_batch=SimpleNamespace(req_ids=["r"]))
        cls.record_runner_batch(runner, parent, lambda: self.fail("must not correct"))
        runner.use_async_spec_decode = True
        runner.input_batch.prev_req_id_to_index = {"r": 0}
        cls.record_runner_batch(runner, parent, None)
        cls.record_runner_skip(runner, parent, "zero_tokens")
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([r["phase_unknown_reason"] for r in rows[1:3]],
                         ["deferred_state_corrections", "gpu_corrected_indices"])
        self.assertTrue(all(r["requests"][0]["phase"] == "unknown"
                            for r in rows[1:3]))
        self.assertNotIn("cudagraph_mode", rows[3])

    def test_runner_missing_parent_and_observer_failure_leave_native_flow_intact(self):
        trace = self.worker_trace()
        runner = SimpleNamespace(frontier_trace=trace)
        parent = SimpleNamespace(frontier_step_id=None, total_num_scheduled_tokens=0)
        module.FrontierTrace.record_runner_skip(runner, parent, "zero_tokens")
        module.FrontierTrace.record_runner_batch(runner, parent, None)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["observer_error"], "AttributeError")
        self.assertTrue(footer["host_evidence_incomplete"])

    def test_standalone_dummy_never_reuses_retained_sampling_parent(self):
        trace = self.worker_trace()
        stale = SimpleNamespace(frontier_step_id="stale", total_num_scheduled_tokens=9)
        result = object()
        worker = SimpleNamespace(frontier_trace=trace, model_runner=SimpleNamespace(
            execute_model_state=SimpleNamespace(scheduler_output=stale)))
        @module.FrontierTrace.on_worker_call
        def execute_dummy_batch(worker):
            return result
        self.assertIs(execute_dummy_batch(worker), result)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([r["parent_id"] for r in rows[1:-1]], [None, None])
        self.assertTrue(all("step_id" not in r for r in rows[1:-1]))
        self.assertEqual(rows[-1]["missing_parent_count"], 1)
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_dummy_dispatch_has_native_host_shapes_but_no_causal_or_graph_claim(self):
        trace = self.worker_trace()
        descriptor = SimpleNamespace(num_tokens=8, num_reqs=4, uniform=True,
                                     has_lora=False, num_active_loras=0)
        flags = dict(uniform_decode=True, is_profile=False,
                     is_graph_capturing=True, create_mixed_batch=False)
        module.FrontierTrace.record_runner_dispatch(
            SimpleNamespace(frontier_trace=trace), None, SimpleNamespace(name="FULL"),
            descriptor, 4, False, None, dummy_tokens=[2, 2, 1], dummy_flags=flags)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        row = rows[1]
        self.assertEqual(row["kind"], "runner_dummy_dispatch")
        self.assertIsNone(row["parent_id"])
        self.assertNotIn("step_id", row)
        self.assertEqual((row["num_tokens_unpadded"], row["num_tokens_padded"]), (5, 8))
        self.assertEqual(row["dummy_tokens"], [2, 2, 1])
        self.assertEqual(row["dummy_flags"], flags)
        self.assertEqual(row["graph_execution"], "unknown")
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_dummy_clean_and_observer_failure_preserve_native_return_and_error(self):
        result, failure = object(), SystemExit(7)
        @module.FrontierTrace.on_worker_call
        def execute_dummy_batch(worker):
            if worker.fail:
                raise failure
            return result
        clean = SimpleNamespace(frontier_trace=None, fail=False)
        self.assertIs(execute_dummy_batch(clean), result)
        cls = module.FrontierTrace
        cls.record_runner_dispatch(clean, object(), object(), object(), 0, False,
                                   None, dummy_tokens=object(), dummy_flags=object())
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace, fail=False)
        self.assertIs(execute_dummy_batch(worker), result)
        cls.record_runner_dispatch(worker, None, object(), object(), 0, False, None,
                                   dummy_tokens=[1], dummy_flags={})
        worker.fail = True
        with self.assertRaises(SystemExit) as raised:
            execute_dummy_batch(worker)
        self.assertIs(raised.exception, failure)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["observer_error"], "AttributeError")
        self.assertEqual(footer["native_call_error_count"], 1)
        self.assertEqual(footer["pending_scopes"], 0)
        self.assertTrue(footer["host_evidence_incomplete"])

    def test_dp_result_presence_never_establishes_peer_or_collective_identity(self):
        trace = self.worker_trace()
        runner = SimpleNamespace(frontier_trace=trace)
        parent = SimpleNamespace(frontier_step_id="current",
                                 total_num_scheduled_tokens=5)
        descriptor = SimpleNamespace(num_tokens=8, num_reqs=4, uniform=True,
                                     has_lora=False, num_active_loras=0)
        cls = module.FrontierTrace
        cls.record_runner_dispatch(runner, parent, SimpleNamespace(name="FULL"),
            descriptor, 4, False, False, dp_padding_returned=True)
        cls.record_runner_dispatch(runner, None, SimpleNamespace(name="NONE"),
            descriptor, 4, False, None, dummy_tokens=[2, 2, 1], dummy_flags={},
            dp_padding_returned=False)
        cls.record_runner_dispatch(SimpleNamespace(frontier_trace=None), object(),
            object(), object(), 0, False, None, dp_padding_returned=object())
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual(rows[1]["parent_id"], "current")
        self.assertIsNone(rows[2]["parent_id"])
        self.assertEqual([r["dp_coordination"]["returned"] for r in rows[1:3]],
                         [True, False])
        for row in rows[1:3]:
            self.assertEqual(row["dp_coordination"]["collective_identity"], "unknown")
            self.assertEqual(row["dp_coordination"]["peer_token_counts"], "unobserved")
            self.assertEqual(row["dp_coordination"]["pre_sync_local_mode_and_padding"],
                             "unobserved")
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_nixl_read_records_native_metadata_without_parent_or_lifetime_claim(self):
        cls = module.FrontierTrace
        cls.record_nixl_read(SimpleNamespace(frontier_trace=None), "prepare_begin",
            *([object()] * 10))
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        local, remote = [[1, 2], []], [[6, 7], []]
        class Descriptors:
            shape = (4,)
            def __iter__(self):
                raise AssertionError("Descriptor values must not be read")
        for phase, handle in (("prepare_begin", None), ("prepare_return", 17),
                              ("submit_begin", 17), ("submit_return", 17)):
            cls.record_nixl_read(worker, phase, "req", "remote-req", "prefill", 3,
                local, remote, Descriptors(), Descriptors(), handle)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([r["phase"] for r in rows[1:-1]],
            ["prepare_begin", "prepare_return", "submit_begin", "submit_return"])
        row = rows[2]
        self.assertEqual((row["local_engine_id"], row["remote_engine_id"],
                          row["remote_rank"], row["native_handle"]),
                         ("decode", "prefill", 3, 17))
        self.assertEqual(row["local_block_counts"], [2, 0])
        self.assertEqual(row["descriptor_shapes"], [[4], [4]])
        self.assertIsNone(row["parent_id"])
        self.assertEqual(row["handle_incarnation"], "unknown")
        self.assertEqual(row["device_completion"], "unobserved")
        self.assertNotIn("step_id", row)
        self.assertEqual((local, remote), ([[1, 2], []], [[6, 7], []]))
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_nixl_binding_shares_one_recorder_only_with_native_pull_worker(self):
        cls = module.FrontierTrace
        cls.attach_nixl_trace(SimpleNamespace(frontier_trace=None))
        trace = self.worker_trace()
        class PullConnector:
            connector_worker = SimpleNamespace()
        connector = PullConnector()
        group = SimpleNamespace(has_kv_transfer_group=lambda: True,
                                get_kv_transfer_group=lambda: connector)
        worker = SimpleNamespace(frontier_trace=trace)
        modules = {"vllm.distributed.kv_transfer": group,
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector":
                SimpleNamespace(NixlPullConnector=PullConnector)}
        with patch.dict("sys.modules", modules):
            cls.attach_nixl_trace(worker)
            self.assertIs(connector.connector_worker.frontier_trace, trace)
            group.get_kv_transfer_group = lambda: object()
            cls.attach_nixl_trace(worker)
            with patch.dict("sys.modules", {list(modules)[1]: None}):
                cls.attach_nixl_trace(worker)
                self.assertIsNone(trace.error)
            group.has_kv_transfer_group = lambda: False
            group.get_kv_transfer_group = lambda: self.fail("No group must not be read")
            cls.attach_nixl_trace(worker)
        self.assertEqual((trace.sequence, trace.error), (0, None))

    def test_nixl_observer_errors_and_drops_remain_incomplete(self):
        cls = module.FrontierTrace
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        descs = SimpleNamespace(shape=(1,))
        cls.record_nixl_read(worker, "setup_error", "r", "p", "prefill", 0,
            [[1]], [[2]], descs, descs, 7, "RuntimeError")
        cls.record_nixl_read(worker, "prepare_begin", "r", "p", "prefill", 0,
            [[1]], [[2]], object(), descs, None)
        trace.capacity = 1
        cls.record_nixl_read(worker, "submit_return", "r", "p", "prefill", 0,
            [[1]], [[2]], descs, descs, 7)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual(rows[1]["native_error"], "RuntimeError")
        self.assertEqual(rows[-1]["observer_error"], "AttributeError")
        self.assertEqual(rows[-1]["drop_count"], 1)
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_nixl_done_and_receive_reports_do_not_establish_readiness(self):
        cls = module.FrontierTrace
        cls.record_nixl_completion(SimpleNamespace(frontier_trace=None), object(),
                                   object(), object())
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        cls.record_nixl_completion(worker, "done_observed", "r", 7,
                                   native_state="DONE")
        cls.record_nixl_completion(worker, "state_failed", "r", 7,
                                   native_state="ERR")
        cls.record_nixl_completion(worker, "completion_exception", "r", 7,
                                   native_error="RuntimeError")
        for request_id, failed in (("r", True), ("s", False)):
            cls.record_nixl_completion(worker, "receive_report", request_id, None,
                                       failed=failed)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([r["phase"] for r in rows[1:-1]],
            ["done_observed", "state_failed", "completion_exception", "receive_report",
             "receive_report"])
        self.assertEqual(rows[1]["native_state"], "DONE")
        self.assertIsNone(rows[3]["native_state"])
        self.assertEqual(rows[3]["native_error"], "RuntimeError")
        self.assertEqual([r["failed"] for r in rows[4:6]], [True, False])
        self.assertTrue(all(r["parent_id"] is None and "step_id" not in r
                            for r in rows[1:-1]))
        self.assertTrue(all(r["handle_incarnation"] == "unknown"
                            and r["device_completion"] == "unobserved"
                            and r["scheduler_readiness"] == "unobserved"
                            for r in rows[1:-1]))
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_nixl_completion_errors_and_drops_never_prove_readiness(self):
        cls = module.FrontierTrace
        trace = self.worker_trace()
        cls.record_nixl_completion(SimpleNamespace(frontier_trace=trace),
                                   "done_observed", "r", 7, native_state="DONE")
        trace.capacity = 1
        cls.record_nixl_completion(SimpleNamespace(frontier_trace=trace,
            engine_id="decode"), "receive_report", "r", None, failed=True)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["observer_error"], "AttributeError")
        self.assertEqual(footer["drop_count"], 1)
        self.assertTrue(footer["host_evidence_incomplete"])

    def test_delayed_reads_keep_original_objects_not_current_or_equal_requests(self):
        from dataclasses import dataclass
        @dataclass
        class Request:
            remote: object
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        connector = SimpleNamespace(connector_worker=worker)
        remote = SimpleNamespace(request_id="p", engine_id="prefill")
        first, second = Request(remote), Request(remote)
        cls = module.FrontierTrace
        for step, meta in (("original", first), ("later", second)):
            cls.bind_nixl_source(connector, SimpleNamespace(frontier_step_id=step,
                kv_connector_metadata=SimpleNamespace(reqs_to_recv={"same": meta})))
        descs = SimpleNamespace(shape=(1,))
        for meta in (second, first):
            spec = Request(remote)
            cls.record_nixl_read_source(worker, meta, spec)
            cls.record_nixl_read(worker, "prepare_begin", "same", "p", "prefill", 0,
                [[1]], [[2]], descs, descs, None, read_spec=spec)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        reads = [r for r in rows if r["kind"] == "nixl_read"]
        self.assertEqual([r["source_step_id"] for r in reads], ["later", "original"])
        self.assertEqual([r["receive_sequence"] for r in reads], [2, 1])
        self.assertEqual([r["read_sequence"] for r in reads], [3, 5])
        self.assertTrue(all(r["source_status"] == "observed"
                            and r["parent_id"] is None
                            and r["handle_incarnation"] == "unknown" for r in reads))
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_nixl_source_conflicts_expiry_and_overflow_remain_unknown(self):
        class Request:
            remote = SimpleNamespace(request_id="p", engine_id="prefill")
        cls = module.FrontierTrace
        cls.bind_nixl_source(object(), object())
        cls.record_nixl_read_source(SimpleNamespace(frontier_trace=None), object(),
                                    object())
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        connector = SimpleNamespace(connector_worker=worker)
        meta, read = Request(), Request()
        output = SimpleNamespace(frontier_step_id="first",
            kv_connector_metadata=SimpleNamespace(reqs_to_recv={"r": meta}))
        cls.bind_nixl_source(connector, output)
        cls.bind_nixl_source(connector, output)
        output.frontier_step_id = "conflicting"
        cls.bind_nixl_source(connector, output)
        cls.record_nixl_read_source(worker, meta, read)
        cls.record_nixl_read_source(worker, Request(), Request())
        trace.capacity = 1
        output.kv_connector_metadata.reqs_to_recv = {"r": Request()}
        cls.bind_nixl_source(connector, output)
        trace.capacity = 10000
        cls.record_nixl_read_source(worker,
            output.kv_connector_metadata.reqs_to_recv["r"], Request())
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual(sum(r["kind"] == "nixl_receive_source" for r in rows), 1)
        self.assertTrue(all("source_step_id" not in r for r in rows
                            if r["kind"] == "nixl_read_source"))
        self.assertEqual(rows[-1]["observer_error"], "ValueError")
        self.assertEqual(rows[-1]["drop_count"], 1)
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_nixl_numeric_reuse_requires_an_observed_release_and_keeps_source(self):
        class Request:
            remote = SimpleNamespace(request_id="p", engine_id="prefill")
        cls = module.FrontierTrace
        trace = self.worker_trace()
        trace.capacity = 100000
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        meta = Request()
        cls.bind_nixl_source(SimpleNamespace(connector_worker=worker),
            SimpleNamespace(frontier_step_id="original", kv_connector_metadata=
                            SimpleNamespace(reqs_to_recv={"r": meta})))
        descs = SimpleNamespace(shape=(2,))
        for _ in range(2):
            read = Request()
            cls.record_nixl_read_source(worker, meta, read)
            for phase in ("prepare_return", "submit_return"):
                cls.record_nixl_read(worker, phase, "r", "p", "prefill", 0,
                    [[1], [2]], [[3], [4]], descs, descs, 7, read_spec=read)
            del read
            cls.record_nixl_completion(worker, "done_observed", "r", 7,
                                       native_state="DONE")
            cls.record_nixl_completion(worker, "release_return", "r", 7)
        cls.record_nixl_completion(worker, "receive_report", "r", None, failed=False)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        transfers = [r for r in rows if r["kind"] in
                     ("nixl_read", "nixl_completion")]
        first = transfers[0]["handle_incarnation"]
        second = transfers[4]["handle_incarnation"]
        self.assertNotEqual(first, "unknown")
        self.assertNotEqual(first, second)
        self.assertTrue(all(r["handle_incarnation"] == first for r in transfers[:4]))
        self.assertTrue(all(r["handle_incarnation"] == second for r in transfers[4:8]))
        self.assertTrue(all(r["source_step_id"] == "original" for r in transfers[:8]))
        self.assertEqual(transfers[-1]["handle_incarnation"], "unknown")
        self.assertTrue(all(r["parent_id"] is None for r in transfers))
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_unproven_prepare_never_recovers_through_numeric_reuse(self):
        class Request:
            remote = SimpleNamespace(request_id="p", engine_id="prefill")
        cls = module.FrontierTrace
        for capacity in (1, 100000):
            trace = self.worker_trace()
            trace.capacity = capacity
            worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
            descs = SimpleNamespace(shape=(1,))
            cls.record_nixl_read(worker, "prepare_return", "r", "p", "prefill", 0,
                [[1]], [[2]], descs, descs, 7)
            cls.record_nixl_completion(worker, "failure_cleanup_begin", "r", 7)
            trace.capacity = 100000
            meta, read = Request(), Request()
            cls.bind_nixl_source(SimpleNamespace(connector_worker=worker),
                SimpleNamespace(frontier_step_id="later", kv_connector_metadata=
                                SimpleNamespace(reqs_to_recv={"r": meta})))
            cls.record_nixl_read_source(worker, meta, read)
            cls.record_nixl_read(worker, "prepare_return", "r", "p", "prefill", 0,
                [[1]], [[2]], descs, descs, 7, read_spec=read)
            cls.record_nixl_completion(worker, "done_observed", "r", 7)
            trace.close()
            rows = list(map(json.loads, trace.path.read_text().splitlines()))
            self.assertEqual(rows[-2]["handle_incarnation"], "unknown")

    def test_capacity_drop_keeps_pending_host_scope_and_native_result(self):
        trace = self.worker_trace()
        trace.capacity = 1
        result = object()
        worker = SimpleNamespace(frontier_trace=trace, model_runner=SimpleNamespace())
        @module.FrontierTrace.on_worker_call
        def sample_tokens(worker):
            return result
        self.assertIs(sample_tokens(worker), result)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual((footer["drop_count"], footer["pending_scopes"]), (2, 1))
        self.assertTrue(footer["host_evidence_incomplete"])
