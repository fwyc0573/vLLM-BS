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
