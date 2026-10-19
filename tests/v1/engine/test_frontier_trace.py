# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import json
import tempfile
import unittest
from itertools import product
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

    def test_host_clock_metadata_preserves_process_local_domain(self):
        with patch.object(module.os, "readlink", return_value="time:[42]"):
            trace = module.FrontierTrace(self.inputs, 0)
        clock = trace.manifest["host_clock"]
        self.assertIsNone(clock["error"])
        self.assertEqual(clock["boot_id"], Path(
            "/proc/sys/kernel/random/boot_id").read_text().strip())
        self.assertEqual(clock["time_namespace"], "time:[42]")
        info = module.time.get_clock_info("monotonic")
        self.assertEqual(clock["implementation"], info.implementation)
        self.assertEqual(clock["resolution_seconds"], info.resolution)
        self.assertTrue(clock["monotonic"])
        self.assertEqual(trace.identity["clock_domain"],
                         trace.identity["process_instance"] + ":monotonic")
        self.assertNotIn("offset", clock)
        self.assertFalse(trace.manifest["rank_inventory_verified"])

    def test_unavailable_clock_metadata_does_not_discard_observations(self):
        with patch.object(module.os, "readlink", side_effect=OSError("denied")):
            trace = module.FrontierTrace(self.inputs, 0)
        self.assertEqual(trace.manifest["host_clock"]["error"], "OSError")
        self.assertNotIn("time_namespace", trace.manifest["host_clock"])
        self.assertEqual(trace.manifest["host_clock"]["boot_id"], Path(
            "/proc/sys/kernel/random/boot_id").read_text().strip())
        trace.record("clock_failure_witness")
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual(rows[0]["host_clock"]["error"], "OSError")
        self.assertEqual(rows[1]["kind"], "clock_failure_witness")
        self.assertFalse(rows[-1]["run_verified"])

    def test_light_init_reports_selected_path_without_writing(self):
        with patch.dict(module.os.environ,
                        {"VLLM_FRONTIER_OBSERVER": json.dumps(self.inputs)},
                        clear=True), self.assertLogs(module.logger, "INFO") as logs:
            trace = module.FrontierTrace.from_env(3)
        self.assertIsNotNone(trace)
        self.assertFalse(trace.path.exists())
        self.assertEqual(len(logs.output), 1)
        self.assertIn("Frontier observer initialized:", logs.output[0])
        self.assertIn(f"path={trace.path.absolute()}", logs.output[0])
        self.assertIn(f"process_instance={trace.identity['process_instance']}",
                      logs.output[0])
        self.assertIn("coverage=engine_transport_only engine_request_owner=3",
                      logs.output[0])

    def test_init_failure_reports_only_a_path_selected_before_the_failure(self):
        worker = SimpleNamespace(parallel_config=SimpleNamespace(
            data_parallel_index=1))
        def unavailable_group():
            raise RuntimeError("worker group unavailable")
        groups = SimpleNamespace(get_world_group=unavailable_group)
        selected = Path(self.inputs["output_dir"]) / "initializing.jsonl"
        for raw, expected in (("{", "None"),
                              (json.dumps(self.inputs), str(selected))):
            with self.subTest(raw=raw), patch.dict(module.os.environ,
                    {"VLLM_FRONTIER_OBSERVER": raw}, clear=True), \
                    patch.object(module.uuid, "uuid4",
                                 return_value=SimpleNamespace(hex="initializing")), \
                    patch.dict("sys.modules", {"vllm.distributed":
                        SimpleNamespace(parallel_state=groups)}), \
                    self.assertLogs(module.logger, "ERROR") as logs:
                self.assertIsNone(module.FrontierTrace.from_env(None, worker=worker))
            self.assertIn("initialization failed; trace incomplete", logs.output[0])
            self.assertIn(f"path={expected}", logs.output[0])
            self.assertNotIn("Frontier observer initialized:", logs.output[0])
            self.assertFalse(selected.exists())

    def test_close_reports_persistence_without_run_verification(self):
        trace = module.FrontierTrace(self.inputs, 0)
        with self.assertLogs(module.logger, "INFO") as logs:
            trace.close()
        self.assertEqual(len(logs.output), 2)
        self.assertIn("Frontier observer close started:", logs.output[0])
        self.assertIn("native_error=None", logs.output[0])
        self.assertIn("Frontier observer persisted:", logs.output[1])
        for message in logs.output:
            self.assertIn(f"path={trace.path.absolute()}", message)
            self.assertIn(f"process_instance={trace.identity['process_instance']}",
                          message)
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([row["kind"] for row in rows], ["manifest", "footer"])
        self.assertTrue(rows[-1]["normal_completion"])
        self.assertFalse(rows[-1]["run_verified"])

    def test_diagnostic_logging_failure_preserves_trace_io_and_native_outcome(self):
        class FailingFilter(module.logging.Filter):
            def filter(self, record):
                if (record.msg.startswith(f"Frontier observer {phase}:")
                        or not file_exists and record.levelno >= module.logging.ERROR):
                    raise RuntimeError("diagnostic logging")
                return True
        class FailingHandler(module.logging.Handler):
            def emit(self, record):
                FailingFilter().filter(record)
        result = object()
        for index, (phase, kind, error, file_exists) in enumerate(product(
                ("initialized", "close started", "persisted"), ("filter", "handler"),
                (None, RuntimeError("native")), (False, True))):
            with self.subTest(phase=phase, kind=kind, error=error,
                              file_exists=file_exists):
                inputs = dict(self.inputs)
                with patch.object(module.uuid, "uuid4",
                                  return_value=SimpleNamespace(hex="logging")):
                    inputs["output_dir"] = str(Path(self.inputs["output_dir"])
                                               / str(index) / "reference")
                    reference = module.FrontierTrace(inputs, 0)
                    if file_exists:
                        reference.path.parent.mkdir(parents=True)
                        reference.path.write_text("existing evidence")
                    with self.assertLogs(module.logger, "INFO"):
                        reference.close(error)
                    expected = reference.path.read_bytes()
                    inputs["output_dir"] = str(reference.path.parent.parent / "actual")
                    fault = FailingFilter() if kind == "filter" else FailingHandler()
                    with self.assertLogs(module.logger, "INFO"), \
                            patch.dict(module.os.environ,
                                {"VLLM_FRONTIER_OBSERVER": json.dumps(inputs)},
                                clear=True):
                        add = (module.logger.addFilter if kind == "filter"
                               else module.logger.addHandler)
                        remove = (module.logger.removeFilter if kind == "filter"
                                  else module.logger.removeHandler)
                        add(fault)
                        try:
                            trace = module.FrontierTrace.from_env(0)
                            self.assertIsNotNone(trace)
                            if file_exists:
                                trace.path.parent.mkdir(parents=True)
                                trace.path.write_text("existing evidence")
                            @module.FrontierTrace.on_shutdown
                            def shutdown(engine):
                                if error is not None:
                                    raise error
                                return result
                            engine = SimpleNamespace(frontier_trace=trace)
                            if error is None:
                                self.assertIs(shutdown(engine), result)
                            else:
                                with self.assertRaises(RuntimeError) as raised:
                                    shutdown(engine)
                                self.assertIs(raised.exception, error)
                        finally:
                            remove(fault)
                    self.assertEqual(trace.path.read_bytes(), expected)
                    self.assertEqual(trace.flush_error, reference.flush_error)
                    self.assertTrue(trace.closed)

    def test_close_failure_reports_selected_path_and_failed_file_operation(self):
        original_open = Path.open
        class FileFault:
            def __init__(self, stream, operation):
                self.stream, self.operation = stream, operation
            def __enter__(self):
                return self
            def write(self, content):
                if self.operation == "write":
                    self.stream.write(content[:len(content) // 2])
                    raise OSError("injected partial write")
                return self.stream.write(content)
            def __exit__(self, *args):
                self.stream.close()
                if self.operation == "file_close":
                    raise OSError("injected file close")
        for operation in ("mkdir", "open", "write", "file_close"):
            with self.subTest(operation=operation):
                trace = module.FrontierTrace(self.inputs, 0)
                if operation == "mkdir":
                    blocked = trace.path.parent / "blocked"
                    blocked.write_text("not a directory")
                    trace.path = blocked / trace.path.name
                elif operation == "open":
                    trace.path.write_text("existing evidence")
                def open_stream(path, *args, **kwargs):
                    stream = original_open(path, *args, **kwargs)
                    return (FileFault(stream, operation) if operation in
                            ("write", "file_close") else stream)
                with patch.object(Path, "open", autospec=True,
                                  side_effect=open_stream), \
                        self.assertLogs(module.logger, "INFO") as logs:
                    trace.close()
                self.assertTrue(trace.closed)
                self.assertEqual(trace.flush_error,
                    "OSError" if operation in ("write", "file_close")
                    else "FileExistsError")
                self.assertEqual(len(logs.output), 2)
                self.assertIn("Frontier observer flush failed; trace incomplete:",
                              logs.output[-1])
                self.assertIn(f"path={trace.path.absolute()}", logs.output[-1])
                self.assertIn(f"operation={operation}", logs.output[-1])
                self.assertNotIn("Frontier observer persisted:", logs.output[-1])
                with self.assertNoLogs(module.logger, "INFO"):
                    trace.close()
                if operation == "open":
                    self.assertEqual(trace.path.read_text(), "existing evidence")
                elif operation == "write":
                    content = trace.path.read_bytes()
                    self.assertTrue(content and not content.endswith(b"\n"))
                    with self.assertRaises(json.JSONDecodeError):
                        json.loads(content)
                elif operation == "file_close":
                    rows = list(map(json.loads, trace.path.read_text().splitlines()))
                    self.assertEqual([row["kind"] for row in rows],
                                     ["manifest", "footer"])

    def test_nested_shutdown_preserves_native_result_and_exact_exception(self):
        result = object()
        for error, normal in ((None, True), (SystemExit(0), True),
                              (SystemExit(7), False), (RuntimeError("native"), False)):
            for flush_fails in (False, True):
                with self.subTest(error=error, flush_fails=flush_fails):
                    trace = module.FrontierTrace(self.inputs, 0)
                    engine = SimpleNamespace(frontier_trace=trace)
                    calls, closed_during_outer = [], []
                    if flush_fails:
                        trace.path.write_text("existing evidence")
                    @module.FrontierTrace.on_shutdown
                    def inner(engine):
                        calls.append("inner")
                        if error is not None:
                            raise error
                        return result
                    @module.FrontierTrace.on_shutdown
                    def outer(engine):
                        calls.append("outer")
                        try:
                            return inner(engine)
                        finally:
                            closed_during_outer.append(trace.closed)
                    with self.assertLogs(module.logger, "INFO") as logs:
                        if error is None:
                            self.assertIs(outer(engine), result)
                        else:
                            with self.assertRaises(type(error)) as raised:
                                outer(engine)
                            self.assertIs(raised.exception, error)
                    self.assertEqual(calls, ["outer", "inner"])
                    self.assertEqual(closed_during_outer, [False])
                    self.assertEqual(trace.shutdown_depth, 0)
                    self.assertTrue(trace.closed)
                    self.assertEqual(len(logs.output), 2)
                    self.assertIn("Frontier observer close started:", logs.output[0])
                    self.assertIn("native_error=" + ("None" if error is None
                                  else type(error).__name__), logs.output[0])
                    if flush_fails:
                        self.assertEqual(trace.flush_error, "FileExistsError")
                        self.assertEqual(trace.path.read_text(), "existing evidence")
                    else:
                        footer = json.loads(trace.path.read_text().splitlines()[-1])
                        self.assertEqual(footer["normal_completion"], normal)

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

    def test_forward_event_storage_preserves_identity_and_releases_completed_pairs(
        self,
    ):
        from unittest.mock import Mock
        trace = self.worker_trace()
        parent = SimpleNamespace(frontier_step_id="step", total_num_scheduled_tokens=32)
        runner = SimpleNamespace(frontier_trace=trace)
        start, end = Mock(), Mock()
        end.query.return_value = False
        start.elapsed_time.return_value = 2.5
        stream = SimpleNamespace(device="cuda:0", cuda_stream=7)
        cuda = SimpleNamespace(Event=Mock(side_effect=[start, end]),
                               current_stream=Mock(return_value=stream))
        token = module._worker_call.set((trace, parent, 17, "step"))
        self.addCleanup(module._worker_call.reset, token)
        with patch.dict("sys.modules", torch=SimpleNamespace(cuda=cuda)):
            source = module.FrontierTrace.begin_forward(runner, parent)
        start.record.assert_called_once_with(stream)
        end.record.assert_not_called()
        module.FrontierTrace.end_forward(source)
        end.record.assert_called_once_with(stream)
        trace.collect_forward_events()
        start.elapsed_time.assert_not_called()
        parent.frontier_step_id = "later"
        end.query.return_value = True
        trace.collect_forward_events()
        trace.collect_forward_events()
        self.assertFalse(trace.forward_events)
        rows = [json.loads(row) for row in trace.records.splitlines()]
        timed = [row for row in rows if row["kind"] == "runner_forward_device"]
        self.assertEqual(len(timed), 1)
        self.assertEqual((timed[0]["step_id"], timed[0]["execute_scope_id"],
                          timed[0]["forward_device_ms"]), ("step", 17, 2.5))
        start.synchronize.assert_not_called()
        end.synchronize.assert_not_called()
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["device_timing_completed"], 1)
        self.assertFalse(footer["device_timing_incomplete"])

    def test_forward_begin_encoding_failure_keeps_device_footer_incomplete(self):
        trace = self.worker_trace()
        parent = SimpleNamespace(total_num_scheduled_tokens=1)
        token = module._worker_call.set((trace, parent, 1, "p"))
        try:
            with patch.object(module.json, "dumps", side_effect=ValueError("encode")):
                self.assertIsNone(module.FrontierTrace.begin_forward(
                    SimpleNamespace(frontier_trace=trace), parent))
        finally:
            module._worker_call.reset(token)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertTrue(footer["device_timing_incomplete"])

    def test_incomplete_pair_does_not_hide_a_later_completed_stream(self):
        from unittest.mock import Mock
        for ended in (False, True):
            with self.subTest(ended=ended):
                trace = self.worker_trace()
                incomplete, complete, start = Mock(), Mock(), Mock()
                incomplete.query.return_value = False
                complete.query.return_value = True
                start.elapsed_time.return_value = 1.5
                trace.forward_events = {
                    1: dict(start=Mock(), end=incomplete, ended=ended, fields={}),
                    2: dict(start=start, end=complete, ended=True,
                            fields=dict(forward_id=2, stream_id=9))}
                trace.collect_forward_events()
                self.assertEqual(list(trace.forward_events), [1])
                self.assertEqual(trace.device_timing_completed, 1)
                self.assertEqual(incomplete.query.call_count, int(ended))
                start.elapsed_time.assert_called_once_with(complete)

    def test_forward_event_allocation_requires_retained_parented_positive_begin(self):
        from unittest.mock import Mock
        for mode in ("clean", "parent", "wrong_object", "zero", "capacity"):
            with self.subTest(mode=mode):
                trace = self.worker_trace()
                parent = SimpleNamespace(
                    total_num_scheduled_tokens=0 if mode == "zero" else 1)
                token = module._worker_call.set((trace, parent, 1,
                                                None if mode == "parent" else "p"))
                if mode == "capacity":
                    trace.capacity = 1
                cuda = Mock()
                try:
                    with patch.dict("sys.modules", torch=SimpleNamespace(cuda=cuda)):
                        result = module.FrontierTrace.begin_forward(
                            SimpleNamespace(
                                frontier_trace=None if mode == "clean" else trace),
                            SimpleNamespace() if mode == "wrong_object" else parent)
                    self.assertIsNone(result)
                    self.assertEqual(cuda.mock_calls, [])
                    self.assertFalse(trace.forward_events)
                finally:
                    module._worker_call.reset(token)

    def forward_fixture(self, trace, *, fault=None, native_error=None):
        import ast
        from contextlib import contextmanager
        path = source.parent / "worker/gpu_model_runner.py"
        runner = next(n for n in ast.parse(path.read_text()).body
                      if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner")
        execute = next(n for n in runner.body if isinstance(n, ast.FunctionDef)
                       and n.name == "execute_model")
        forward = next(n for n in ast.walk(execute) if isinstance(n, ast.With)
                       and any(isinstance(s, ast.Assign)
                               and isinstance(s.value, ast.Call)
                               and isinstance(s.value.func, ast.Attribute)
                               and s.value.func.attr == "_model_forward"
                               for s in n.body))
        calls, events = [], []
        stream = SimpleNamespace(device="cuda:0", cuda_stream=1)
        class Event:
            def __init__(event, **kwargs):
                self.assertEqual(kwargs, {"enable_timing": True})
                if fault == "allocate":
                    raise ValueError(fault)
                event.index, event.ready = len(events), False
                events.append(event)
            def record(event, selected):
                calls.append(("record", event.index, selected.cuda_stream))
                if fault == ("start" if event.index % 2 == 0 else "end"):
                    raise ValueError(fault)
            def query(event):
                calls.append(("query", event.index))
                if fault == "query":
                    raise ValueError(fault)
                return event.ready
            def elapsed_time(event, end):
                self.assertTrue(end.ready, "elapsed_time before completion")
                self.assertEqual(end.index, event.index + 1)
                calls.append(("elapsed", event.index, end.index))
                if fault == "elapsed":
                    raise ValueError(fault)
                return 1.25 + event.index
            def synchronize(event):
                self.fail("device timer must never synchronize")
        @contextmanager
        def context(name):
            calls.append(("enter", name))
            yield None
            calls.append(("exit", name))
        result = object()
        def model(**kwargs):
            calls.append("model")
            if native_error is not None:
                raise native_error
            return result
        state = SimpleNamespace(frontier_trace=trace, vllm_config=None,
            _model_forward=model, maybe_get_kv_connector_output=lambda *a, **k:
            context("connector"))
        worker = SimpleNamespace(frontier_trace=trace, model_runner=state)
        names = {n.id: None for n in ast.walk(forward) if isinstance(n, ast.Name)}
        names.update(FrontierTrace=module.FrontierTrace, model_kwargs={},
            set_forward_context=lambda *a, **k: context("forward"),
            record_function_or_nullcontext=lambda name: context(name))
        function = ast.parse("def execute_model(worker, scheduler_output):\n"
                             "    self = worker.model_runner\n").body[0]
        function.body.extend(
            [forward, ast.Return(ast.Name("model_output", ast.Load()))])
        exec(compile(ast.fix_missing_locations(ast.Module([function], [])),
                     str(path), "exec"), names)
        cuda = SimpleNamespace(Event=Event, current_stream=lambda: stream)
        return SimpleNamespace(calls=calls, events=events, stream=stream,
            worker=worker, result=result, torch=SimpleNamespace(cuda=cuda),
            execute=module.FrontierTrace.on_worker_call(names["execute_model"]))

    def test_forward_device_events_bracket_native_forward_and_wait_for_completion(self):
        trace = self.worker_trace()
        fixture = self.forward_fixture(trace)
        parent = SimpleNamespace(
            frontier_step_id="forward", total_num_scheduled_tokens=32)
        with patch.dict("sys.modules", torch=fixture.torch):
            self.assertIs(fixture.execute(fixture.worker, parent), fixture.result)
        calls = fixture.calls
        self.assertLess(calls.index(("enter", "connector")),
                        calls.index(("record", 0, 1)))
        self.assertLess(calls.index(("record", 0, 1)), calls.index("model"))
        self.assertLess(calls.index("model"), calls.index(("record", 1, 1)))
        self.assertLess(calls.index(("record", 1, 1)),
                        calls.index(("exit", "connector")))
        trace.collect_forward_events()
        self.assertFalse(any(call[0] == "elapsed" for call in calls
                             if isinstance(call, tuple)))
        fixture.events[1].ready = True
        trace.collect_forward_events()
        trace.collect_forward_events()
        rows = list(map(json.loads, trace.records.splitlines()))
        timed = [r for r in rows if r["kind"] == "runner_forward_device"]
        self.assertEqual(len(timed), 1)
        self.assertEqual((timed[0]["step_id"], timed[0]["scope_id"],
                          timed[0]["forward_device_ms"]), ("forward", 1, 1.25))
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["device_timing_completed"], 1)
        self.assertFalse(footer["device_timing_incomplete"])

    def test_forward_pairs_keep_execute_identity_across_streams_and_output_threads(
        self,
    ):
        from concurrent.futures import ThreadPoolExecutor
        trace = self.worker_trace()
        fixture = self.forward_fixture(trace)
        outputs = []
        @module.FrontierTrace.on_worker_call
        def sample_tokens(worker):
            worker.model_runner.execute_model_state = None
            return self.async_output_fixture().create()
        with patch.dict("sys.modules", torch=fixture.torch):
            for index in range(2):
                fixture.stream = SimpleNamespace(device="cuda:0", cuda_stream=index + 1)
                fixture.torch.cuda.current_stream = lambda: fixture.stream
                parent = SimpleNamespace(frontier_step_id=f"p{index}",
                                         total_num_scheduled_tokens=32)
                fixture.execute(fixture.worker, parent)
                fixture.worker.model_runner.execute_model_state = SimpleNamespace(
                    scheduler_output=parent)
                outputs.append(sample_tokens(fixture.worker))
                parent.frontier_step_id = "mutated"
        fixture.events[3].ready = True
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(outputs[1].get_output).result()
        self.assertFalse(fixture.events[1].ready)
        fixture.events[1].ready = True
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(outputs[0].get_output).result()
        rows = list(map(json.loads, trace.records.splitlines()))
        timings = {r["forward_id"]: r for r in rows
                   if r["kind"] == "runner_forward_device"}
        ready = [r for r in rows if r["kind"] == "runner_async_output_ready"]
        returned = [r for r in rows if r["kind"] == "runner_async_output_return"]
        self.assertEqual([r["step_id"] for r in ready], ["p1", "p0"])
        self.assertEqual([r["step_id"] for r in returned], ["p1", "p0"])
        self.assertEqual(len(timings), 2)
        for row in ready + returned:
            timed = timings[row["forward_id"]]
            self.assertEqual(timed["step_id"], row["step_id"])
            self.assertEqual(timed["scope_id"], row["forward_scope_id"])
            self.assertNotEqual(timed["scope_id"], row["scope_id"])
        self.assertEqual(sorted(r["stream_id"] for r in timings.values()), [1, 2])

    def test_forward_host_boundaries_exclude_event_record_work(self):
        trace = self.worker_trace()
        fixture = self.forward_fixture(trace)
        parent = SimpleNamespace(frontier_step_id="p", total_num_scheduled_tokens=1)
        original_record, event_type = trace.record, fixture.torch.cuda.Event
        with patch.object(module.time, "monotonic_ns", return_value=10) as clock:
            def record(kind, *args, **kwargs):
                result = original_record(kind, *args, **kwargs)
                if kind == "runner_forward_begin":
                    clock.return_value = 20
                return result
            def event(**kwargs):
                value = event_type(**kwargs)
                native = value.record
                def timed_record(stream):
                    clock.return_value += 10
                    native(stream)
                value.record = timed_record
                return value
            def model(**kwargs):
                clock.return_value = 100
                return fixture.result
            fixture.torch.cuda.Event = event
            fixture.worker.model_runner._model_forward = model
            with patch.object(trace, "record", side_effect=record), \
                    patch.dict("sys.modules", torch=fixture.torch):
                self.assertIs(fixture.execute(fixture.worker, parent), fixture.result)
            fixture.events[1].ready = True
            trace.collect_forward_events()
        rows = list(map(json.loads, trace.records.splitlines()))
        begin = next(r for r in rows if r["kind"] == "runner_forward_begin")
        device = next(r for r in rows if r["kind"] == "runner_forward_device")
        self.assertNotIn("model_forward_call_host_ns", begin)
        self.assertEqual(device["model_forward_call_host_ns"], 30)
        self.assertEqual(device["forward_start_record_host_ns"], 20)
        self.assertEqual(device["model_forward_return_host_ns"], 100)
        self.assertEqual(device["forward_end_record_host_ns"], 110)

    def test_sample_boundary_follows_native_context_and_preserves_failures(self):
        import ast
        from contextlib import contextmanager
        path = source.parent / "worker/gpu_model_runner.py"
        runner = next(n for n in ast.parse(path.read_text()).body
                      if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner")
        body = next(n for n in runner.body if isinstance(n, ast.FunctionDef)
                    and n.name == "sample_tokens")
        start = next(i for i, n in enumerate(body.body) if isinstance(n, ast.With))
        end = next(i for i, n in enumerate(body.body) if isinstance(n, ast.Expr)
                   and isinstance(n.value, ast.Call)
                   and isinstance(n.value.func, ast.Attribute)
                   and n.value.func.attr == "_update_states_after_model_execute")
        body.body = body.body[start:end] + [ast.Return(ast.Name("sampler_output",
                                                               ast.Load()))]
        body.decorator_list, body.returns = [], None
        for fault in (None, "native", "context", "observer", "capacity", "clean",
                      "missing_forward", "foreign_forward"):
            with self.subTest(fault=fault):
                trace, result = self.worker_trace(), object()
                failure = RuntimeError("native")
                parent = SimpleNamespace(frontier_step_id="original",
                                         total_num_scheduled_tokens=1)
                parent._frontier_forward_source = (trace, 5, 3, "original")
                if fault == "missing_forward":
                    del parent._frontier_forward_source
                elif fault == "foreign_forward":
                    parent._frontier_forward_source = (object(), 5, 3, "original")
                state = SimpleNamespace(
                    frontier_trace=None if fault == "clean" else trace,
                    execute_model_state=SimpleNamespace(scheduler_output=parent))
                worker = SimpleNamespace(frontier_trace=state.frontier_trace,
                                         model_runner=state)
                calls = []
                @contextmanager
                def context(name):
                    calls.append("enter")
                    yield
                    if fault == "context":
                        raise failure
                    calls.append("exit")
                def sample(*args):
                    calls.append("sample")
                    if fault == "native":
                        raise failure
                    parent.frontier_step_id = "later_mutation"
                    return result
                state._sample = sample
                namespace = dict(FrontierTrace=module.FrontierTrace,
                    record_function_or_nullcontext=context, scheduler_output=parent,
                    logits=None, spec_decode_metadata=None)
                exec(compile(ast.fix_missing_locations(ast.Module([body], [])),
                             str(path), "exec"), namespace)
                @module.FrontierTrace.on_worker_call
                def sample_tokens(worker):
                    return namespace["sample_tokens"](worker.model_runner, None)
                original = trace.record
                def record(kind, *args, **kwargs):
                    if kind == "runner_sample_return":
                        self.assertEqual(calls, ["enter", "sample", "exit"])
                        if fault == "observer":
                            raise ValueError("observer")
                    return original(kind, *args, **kwargs)
                if fault == "capacity":
                    trace.capacity = 1
                with patch.object(trace, "record", side_effect=record), \
                        patch.object(module.time, "monotonic_ns", **(
                            {"side_effect": AssertionError("Disabled clock")}
                            if fault == "clean" else {"return_value": 42})):
                    if fault in ("native", "context"):
                        with self.assertRaises(RuntimeError) as raised:
                            sample_tokens(worker)
                        self.assertIs(raised.exception, failure)
                    else:
                        self.assertIs(sample_tokens(worker), result)
                rows = list(map(json.loads, trace.records.splitlines()))
                returned = [r for r in rows if r["kind"] == "runner_sample_return"]
                self.assertEqual(len(returned), int(fault is None))
                if fault is None:
                    self.assertEqual((returned[0]["step_id"], returned[0]["forward_id"],
                        returned[0]["forward_scope_id"],
                        returned[0]["sample_return_host_ns"]),
                        ("original", 5, 3, 42))
                if fault == "foreign_forward":
                    self.assertEqual(trace.error, "ValueError")

    def test_forward_collection_fault_at_worker_entry_preserves_native_return(self):
        trace = self.worker_trace()
        expected = object()
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            return expected
        with patch.object(trace, "collect_forward_events",
                          side_effect=MemoryError("snapshot")):
            self.assertIs(execute_model(SimpleNamespace(frontier_trace=trace),
                SimpleNamespace(frontier_step_id="p", total_num_scheduled_tokens=1)),
                expected)
        self.assertEqual(trace.error, "MemoryError")
        self.assertEqual(trace.pending_scopes, 0)
        self.assertIsNone(module._worker_call.get())

    def test_forward_without_output_is_collected_by_next_worker_boundary(self):
        trace = self.worker_trace()
        fixture = self.forward_fixture(trace)
        parent = SimpleNamespace(
            frontier_step_id="nonreturn", total_num_scheduled_tokens=32)
        with patch.dict("sys.modules", torch=fixture.torch):
            fixture.execute(fixture.worker, parent)
        fixture.events[1].ready = True
        @module.FrontierTrace.on_worker_call
        def sample_tokens(worker):
            return None
        fixture.worker.model_runner.execute_model_state = SimpleNamespace(
            scheduler_output=parent)
        self.assertIsNone(sample_tokens(fixture.worker))
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["device_timing_completed"], 1)
        self.assertEqual(footer["pending_device_timings"], 0)
        self.assertFalse(footer["device_timing_incomplete"])

    def test_forward_event_admission_and_failures_preserve_native_execution(self):
        for fault in ("clean", "parent", "capacity", "allocate", "start", "end",
                      "query", "elapsed", "pending", "native", "record"):
            with self.subTest(fault=fault):
                trace = self.worker_trace()
                native_error = (RuntimeError("native forward")
                                if fault == "native" else None)
                fixture = self.forward_fixture(None if fault == "clean" else trace,
                    fault=fault, native_error=native_error)
                parent = SimpleNamespace(
                    frontier_step_id=None if fault == "parent" else "p",
                                         total_num_scheduled_tokens=32)
                if fault == "capacity":
                    trace.capacity = 1
                with patch.dict("sys.modules", torch=fixture.torch):
                    if native_error is None:
                        self.assertIs(
                            fixture.execute(fixture.worker, parent), fixture.result)
                    else:
                        with self.assertRaises(RuntimeError) as raised:
                            fixture.execute(fixture.worker, parent)
                        self.assertIs(raised.exception, native_error)
                if fault in ("clean", "parent", "capacity", "allocate"):
                    self.assertEqual(fixture.events, [])
                if fault not in ("pending", "native"):
                    for event in fixture.events:
                        event.ready = True
                if fault == "record":
                    trace.capacity = len(trace.records)
                trace.close()
                rows = list(map(json.loads, trace.path.read_text().splitlines()))
                self.assertFalse(any(r["kind"] == "runner_forward_device"
                                     for r in rows))
                if fault not in ("clean", "parent", "capacity"):
                    self.assertTrue(rows[-1]["device_timing_incomplete"])
                if fault in ("pending", "native"):
                    self.assertEqual(rows[-1]["pending_device_timings"], 1)

    def test_close_collection_failure_is_reported_without_escaping(self):
        trace = self.worker_trace()
        with patch.object(trace, "collect_forward_events",
                          side_effect=MemoryError("snapshot")):
            trace.close()
        self.assertEqual(trace.flush_error, "MemoryError")
        self.assertFalse(trace.path.exists())

    def test_invalid_device_duration_never_becomes_a_numeric_record(self):
        for duration in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(duration=duration):
                trace = self.worker_trace()
                fixture = self.forward_fixture(trace)
                parent = SimpleNamespace(
                    frontier_step_id="p", total_num_scheduled_tokens=32)
                with patch.dict("sys.modules", torch=fixture.torch):
                    fixture.execute(fixture.worker, parent)
                fixture.events[1].ready = True
                with patch.object(fixture.events[0], "elapsed_time",
                                  return_value=duration):
                    trace.close()
                rows = list(map(json.loads, trace.path.read_text().splitlines()))
                self.assertFalse(any(row["kind"] == "runner_forward_device"
                                     for row in rows))
                self.assertEqual(rows[-1]["device_timing_failed"], 1)
                self.assertTrue(rows[-1]["device_timing_incomplete"])

    def async_output_fixture(self, *, sync_error=None, output_error=None):
        import ast
        from contextlib import nullcontext
        path = source.parent / "worker/gpu_model_runner.py"
        body = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef)
                    and n.name == "AsyncGPUModelRunnerOutput")
        calls = []
        def synchronize():
            calls.append("synchronize")
            if sync_error is not None:
                raise sync_error
            calls.append("synchronize_return")
        def tolist():
            self.assertIn("synchronize_return", calls)
            calls.append("tolist")
            if output_error is not None:
                raise output_error
            return [[7], [8]]
        event = SimpleNamespace(synchronize=synchronize,
                                record=lambda: calls.append("event_record"))
        tensor = SimpleNamespace(shape=(2, 1), tolist=tolist)
        tensor.to = lambda *a, **kw: calls.append((a, kw)) or tensor
        stream = SimpleNamespace(wait_stream=lambda s: calls.append("wait_stream"))
        namespace = dict(FrontierTrace=module.FrontierTrace,
            AsyncModelRunnerOutput=object, torch=SimpleNamespace(cuda=SimpleNamespace(
                Event=lambda **kw: event, current_stream=lambda: "default",
                stream=lambda s: nullcontext())))
        tree = ast.Module([ast.ImportFrom(module="__future__",
            names=[ast.alias(name="annotations")], level=0), body], [])
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
        result = SimpleNamespace()
        return SimpleNamespace(calls=calls, result=result,
            create=lambda: namespace["AsyncGPUModelRunnerOutput"](
                result, tensor, None, [1], stream, 100))

    def test_async_output_transports_creation_parent_across_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        trace, fixture = self.worker_trace(), self.async_output_fixture()
        parent = SimpleNamespace(frontier_step_id="created",
                                 total_num_scheduled_tokens=32)
        worker = SimpleNamespace(frontier_trace=trace, model_runner=SimpleNamespace(
            execute_model_state=SimpleNamespace(scheduler_output=parent)))
        @module.FrontierTrace.on_worker_call
        def sample_tokens(worker):
            worker.model_runner.execute_model_state = None
            return fixture.create()
        output = sample_tokens(worker)
        parent.frontier_step_id = "later_mutation"
        other = SimpleNamespace(frontier_step_id="other", total_num_scheduled_tokens=1)
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            return output.get_output()
        with ThreadPoolExecutor(max_workers=1) as executor:
            self.assertIs(executor.submit(execute_model, worker, other).result(),
                          fixture.result)
        rows = list(map(json.loads, trace.records.splitlines()))
        ready = [r for r in rows if r["kind"] == "runner_async_output_ready"]
        returned = [r for r in rows if r["kind"] == "runner_async_output_return"]
        self.assertEqual(len(ready), 1)
        self.assertEqual(len(returned), 1)
        self.assertEqual((returned[0]["step_id"], returned[0]["scope_id"]),
                         ("created", 1))
        self.assertGreater(returned[0]["sequence"], ready[0]["sequence"])
        self.assertEqual((ready[0]["step_id"], ready[0]["parent_id"],
                          ready[0]["scope_id"], ready[0]["total_num_scheduled_tokens"]),
                         ("created", "created", 1, 32))
        self.assertEqual(ready[0]["completion"], "ready_event_synchronize_return")
        self.assertEqual(fixture.result.sampled_token_ids, [[7], []])
        self.assertEqual(fixture.calls.count("synchronize"), 1)
        self.assertIsNone(module._worker_call.get())
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["pending_async_outputs"], 0)
        self.assertFalse(footer["host_evidence_incomplete"])

    def test_async_output_readiness_follows_sync_and_preserves_native_errors(self):
        for site in (None, "synchronize", "assembly"):
            with self.subTest(site=site):
                failure = RuntimeError("native failure")
                trace = self.worker_trace()
                fixture = self.async_output_fixture(
                    sync_error=failure if site == "synchronize" else None,
                    output_error=failure if site == "assembly" else None)
                parent = SimpleNamespace(frontier_step_id="p",
                                         total_num_scheduled_tokens=1)
                worker = SimpleNamespace(frontier_trace=trace)
                @module.FrontierTrace.on_worker_call
                def execute_model(worker, scheduler_output):
                    return fixture.create()
                output = execute_model(worker, parent)
                original = trace.record
                def record(kind, *args, **kwargs):
                    if kind == "runner_async_output_ready":
                        self.assertEqual(fixture.calls[-1], "synchronize_return")
                    if kind == "runner_async_output_return":
                        self.assertEqual(fixture.calls[-1], "tolist")
                    return original(kind, *args, **kwargs)
                with patch.object(trace, "record", side_effect=record):
                    if site is None:
                        self.assertIs(output.get_output(), fixture.result)
                    else:
                        with self.assertRaises(RuntimeError) as raised:
                            output.get_output()
                        self.assertIs(raised.exception, failure)
                rows = list(map(json.loads, trace.records.splitlines()))
                self.assertEqual(sum(r["kind"] == "runner_async_output_ready"
                                     for r in rows), int(site != "synchronize"))
                self.assertEqual(sum(r["kind"] == "runner_async_output_return"
                                     for r in rows), int(site is None))
                self.assertEqual(fixture.calls.count("synchronize"), 1)
                trace.close()
                footer = json.loads(trace.path.read_text().splitlines()[-1])
                self.assertEqual(footer["pending_async_outputs"],
                                 int(site == "synchronize"))
                if site == "synchronize":
                    self.assertTrue(footer["host_evidence_incomplete"])

    def test_async_output_disabled_unknown_parent_and_faults_remain_unqualified(self):
        for mode in ("disabled", "unknown", "record", "return_record", "capacity"):
            with self.subTest(mode=mode):
                trace, fixture = self.worker_trace(), self.async_output_fixture()
                worker = SimpleNamespace(frontier_trace=None if mode == "disabled"
                                         else trace)
                parent = SimpleNamespace(frontier_step_id=None if mode == "unknown"
                                         else "p", total_num_scheduled_tokens=1)
                @module.FrontierTrace.on_worker_call
                def execute_model(worker, scheduler_output):
                    return fixture.create()
                output = execute_model(worker, parent)
                original = trace.record
                def record(kind, *args, **kwargs):
                    if ((mode == "record" and kind == "runner_async_output_ready")
                            or (mode == "return_record"
                                and kind == "runner_async_output_return")):
                        raise ValueError("observer failure")
                    return original(kind, *args, **kwargs)
                if mode == "capacity":
                    trace.capacity = len(trace.records)
                with patch.object(trace, "record", side_effect=record), \
                        patch.object(module.logger, "info",
                                     side_effect=RuntimeError("logger failure")), \
                        patch.object(module.time, "monotonic_ns", **(
                            {"side_effect": AssertionError("Disabled clock")}
                            if mode == "disabled" else {"return_value": 42})):
                    self.assertIs(output.get_output(), fixture.result)
                trace.close()
                rows = list(map(json.loads, trace.path.read_text().splitlines()))
                ready = [r for r in rows if r["kind"] == "runner_async_output_ready"]
                returned = [r for r in rows
                            if r["kind"] == "runner_async_output_return"]
                self.assertEqual(len(ready), int(mode in ("unknown", "return_record")))
                self.assertEqual(len(returned), int(mode in ("unknown", "record")))
                if returned:
                    self.assertEqual(returned[0]["output_return_host_ns"], 42)
                if mode == "unknown":
                    self.assertIsNone(ready[0]["parent_id"])
                    self.assertIsNone(ready[0]["step_id"])
                if mode in ("record", "return_record"):
                    self.assertEqual(rows[-1]["observer_error"], "ValueError")
                if mode == "capacity":
                    self.assertEqual(rows[-1]["drop_count"], 2)
                if mode != "disabled":
                    self.assertTrue(rows[-1]["host_evidence_incomplete"])
                self.assertEqual(rows[-1]["pending_async_outputs"],
                                 int(mode in ("record", "capacity")))

    def test_concurrent_records_keep_sequence_capacity_and_footer_consistent(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        trace = self.worker_trace()
        first_clock, second_clock, release = Event(), Event(), Event()
        def clock():
            if not first_clock.is_set():
                first_clock.set()
                if not release.wait(3):
                    raise AssertionError("test did not release first record")
                return 1
            second_clock.set()
            return 2
        with patch.object(module.time, "monotonic_ns", side_effect=clock), \
                ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(trace.record, "first")
            self.assertTrue(first_clock.wait(3))
            second = executor.submit(trace.record, "second")
            second_clock.wait(0.1)
            release.set()
            first.result()
            second.result()
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([(r["kind"], r["sequence"]) for r in rows[1:-1]],
                         [("first", 1), ("second", 2)])
        self.assertEqual((rows[-1]["record_count"], rows[-1]["final_sequence"]), (2, 2))
        self.assertLessEqual(len(trace.records), trace.capacity)

    def test_concurrent_capacity_check_and_close_use_complete_records(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        for mode in ("capacity", "close"):
            with self.subTest(mode=mode):
                trace = self.worker_trace()
                entered, release, attempted = Event(), Event(), Event()
                class Buffer(bytearray):
                    def extend(self, value):
                        if not entered.is_set():
                            entered.set()
                            if not release.wait(3):
                                raise AssertionError("test did not release buffer")
                        super().extend(value)
                trace.records = Buffer()
                row = dict(trace.identity, kind="item", sequence=1, time_ns=1)
                trace.capacity = len((json.dumps(row) + "\n").encode())
                def concurrent():
                    attempted.set()
                    return trace.record("item") if mode == "capacity" else trace.close()
                with patch.object(module.time, "monotonic_ns", return_value=1), \
                        ThreadPoolExecutor(max_workers=2) as executor:
                    first = executor.submit(trace.record, "item")
                    self.assertTrue(entered.wait(3))
                    second = executor.submit(concurrent)
                    self.assertTrue(attempted.wait(3))
                    self.assertFalse(second.done())
                    release.set()
                    self.assertEqual(first.result(), 1)
                    self.assertIsNone(second.result())
                trace.close()
                rows = list(map(json.loads, trace.path.read_text().splitlines()))
                self.assertEqual(len(rows), 3)
                self.assertEqual(rows[-1]["record_count"], 1)
                self.assertEqual(rows[-1]["drop_count"], int(mode == "capacity"))
                self.assertLessEqual(len(trace.records), trace.capacity)

    def test_worker_end_cannot_borrow_another_retained_record(self):
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace)
        parent = SimpleNamespace(frontier_step_id="p", total_num_scheduled_tokens=1)
        original = trace.record
        def record(kind, *args, **kwargs):
            if kind == "worker_end":
                original("runner_async_output_ready", step_id="older")
                trace.capacity = len(trace.records)
            return original(kind, *args, **kwargs)
        result = object()
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            return result
        with patch.object(trace, "record", side_effect=record):
            self.assertIs(execute_model(worker, parent), result)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual((footer["pending_scopes"], footer["drop_count"]), (1, 1))
        self.assertTrue(footer["host_evidence_incomplete"])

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

    def graph_wrapper_call(self):
        """Execute the native wrapper method with CPU-only CUDA boundary stubs."""
        import ast
        import dataclasses
        from collections import namedtuple
        from contextlib import ExitStack, nullcontext
        from enum import Enum
        from typing import Any
        fixture = SimpleNamespace(calls=[], output=object(), error=None)
        mode = Enum("Mode", "NONE FULL PIECEWISE")
        descriptor = namedtuple("Descriptor", (
            "num_tokens num_reqs uniform has_lora num_active_loras"))(8, 2, True,
                                                                    False, 0)
        fixture.context = SimpleNamespace(batch_descriptor=descriptor,
                                         cudagraph_runtime_mode=mode.FULL)
        def native(name):
            fixture.calls.append(name)
            if fixture.error is not None and fixture.error[0] == name:
                raise fixture.error[1]
            return fixture.output
        class Graph:
            def replay(self):
                native("replay")
        torch = SimpleNamespace(Tensor=type("Tensor", (), {}),
            cuda=SimpleNamespace(CUDAGraph=Graph,
                                 graph=lambda *a, **kw: nullcontext()))
        namespace = dict(__name__=__name__, Any=Any, dataclasses=dataclasses,
            torch=torch, BatchDescriptor=type(descriptor), CUDAGraphMode=mode,
            ExitStack=ExitStack, FrontierTrace=module.FrontierTrace,
            is_forward_context_available=lambda: fixture.context is not None,
            get_forward_context=lambda: fixture.context,
            validate_cudagraph_capturing_enabled=lambda: native("validate"),
            set_graph_pool_id=lambda _: native("pool"),
            current_platform=SimpleNamespace(graph_pool_handle=lambda: "pool"),
            current_stream=lambda: None, weak_ref_tensors=lambda value: value,
            get_offloader=lambda: SimpleNamespace(
                sync_prev_onload=lambda: native("sync"),
                join_after_forward=lambda: native("join")),
            compilation_counter=SimpleNamespace(num_cudagraph_captured=0))
        path = source.parents[1] / "compilation/cuda_graph.py"
        tree = ast.parse(path.read_text())
        entry = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "CUDAGraphEntry")
        wrapper = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                       and n.name == "CUDAGraphWrapper")
        call = next(n for n in wrapper.body if isinstance(n, ast.FunctionDef)
                    and n.name == "__call__")
        exec(compile(ast.Module([entry, call], []), str(path), "exec"), namespace)
        fixture.wrapper = SimpleNamespace(runnable=lambda: native("forward"),
            runtime_mode=mode.FULL, concrete_cudagraph_entries={}, graph_pool=None,
            is_debugging_mode=False, cudagraph_options=SimpleNamespace(
                debug_log_enable=False, gc_disable=False, weak_ref_output=False))
        fixture.call = lambda: namespace["__call__"](fixture.wrapper)
        fixture.mode = mode
        return fixture

    def test_graph_host_returns_retain_enclosing_worker_identity(self):
        fixture = self.graph_wrapper_call()
        trace = self.worker_trace()
        parent = SimpleNamespace(frontier_step_id="original",
                                 total_num_scheduled_tokens=8)
        worker = SimpleNamespace(frontier_trace=trace)
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            self.assertIs(fixture.call(), fixture.output)
            return fixture.call()
        self.assertIs(execute_model(worker, parent), fixture.output)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        graphs = [r for r in rows if r["kind"] == "runner_graph_execution"]
        self.assertEqual([r["graph_execution"] for r in graphs], ["capture", "replay"])
        self.assertEqual([(r["step_id"], r["parent_id"], r["scope_id"])
                          for r in graphs], [("original", "original", 1)] * 2)
        self.assertEqual([r["completion"] for r in graphs], ["host_return"] * 2)
        self.assertEqual([r["cudagraph_mode"] for r in graphs], ["FULL"] * 2)
        self.assertEqual(graphs[0]["batch_descriptor"], dict(
            num_tokens=8, num_reqs=2, uniform=True, has_lora=False, num_active_loras=0))
        self.assertEqual(fixture.calls, ["validate", "pool", "sync", "forward",
                                         "join", "sync", "replay"])
        self.assertFalse(rows[-1]["run_verified"])

    def test_nested_graph_calls_restore_the_actual_enclosing_worker(self):
        fixture, trace = self.graph_wrapper_call(), self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace)
        outer = SimpleNamespace(frontier_step_id="outer", total_num_scheduled_tokens=8)
        inner = SimpleNamespace(frontier_step_id="inner", total_num_scheduled_tokens=8)
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            self.assertIs(fixture.call(), fixture.output)
            if scheduler_output is outer:
                execute_model(worker, inner)
                self.assertIs(fixture.call(), fixture.output)
            return fixture.output
        self.assertIs(execute_model(worker, outer), fixture.output)
        before = bytes(trace.records)
        self.assertIs(fixture.call(), fixture.output)
        self.assertEqual(bytes(trace.records), before)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        graphs = [r for r in rows if r["kind"] == "runner_graph_execution"]
        self.assertEqual([(r["parent_id"], r["scope_id"]) for r in graphs],
                         [("outer", 1), ("inner", 3), ("outer", 1)])

    def test_graph_bypass_and_disabled_observer_do_not_fabricate_execution(self):
        for bypass in ("unobserved", "none", "mismatch", "no_context", "disabled"):
            with self.subTest(bypass=bypass):
                fixture, trace = self.graph_wrapper_call(), self.worker_trace()
                parent = SimpleNamespace(frontier_step_id="p",
                                         total_num_scheduled_tokens=8)
                if bypass == "none":
                    fixture.context.cudagraph_runtime_mode = fixture.mode.NONE
                elif bypass == "mismatch":
                    fixture.context.cudagraph_runtime_mode = fixture.mode.PIECEWISE
                elif bypass == "no_context":
                    fixture.context = None
                worker = SimpleNamespace(frontier_trace=(
                    None if bypass == "disabled" else trace))
                @module.FrontierTrace.on_worker_call
                def execute_model(worker, scheduler_output):
                    return fixture.call()
                if bypass == "unobserved":
                    self.assertIs(fixture.call(), fixture.output)
                elif bypass == "disabled":
                    with patch.object(module.json, "dumps",
                                      side_effect=AssertionError), \
                            patch.object(module.time, "monotonic_ns",
                                         side_effect=AssertionError):
                        self.assertIs(execute_model(worker, parent), fixture.output)
                else:
                    self.assertIs(execute_model(worker, parent), fixture.output)
                trace.close()
                rows = list(map(json.loads, trace.path.read_text().splitlines()))
                self.assertFalse(any(r["kind"] == "runner_graph_execution"
                                     for r in rows))

    def test_failed_graph_call_keeps_native_exception_and_no_success_record(self):
        for operation in ("validate", "forward", "join", "replay"):
            with self.subTest(operation=operation):
                fixture, trace = self.graph_wrapper_call(), self.worker_trace()
                if operation == "replay":
                    fixture.call()
                error = SystemExit(7) if operation == "forward" else RuntimeError(
                    operation)
                fixture.error = operation, error
                parent = SimpleNamespace(frontier_step_id="p",
                                         total_num_scheduled_tokens=8)
                worker = SimpleNamespace(frontier_trace=trace)
                @module.FrontierTrace.on_worker_call
                def execute_model(worker, scheduler_output):
                    return fixture.call()
                with self.assertRaises(type(error)) as raised:
                    execute_model(worker, parent)
                self.assertIs(raised.exception, error)
                fixture.error = None
                before = bytes(trace.records)
                fixture.call()
                self.assertEqual(bytes(trace.records), before)
                trace.close()
                rows = list(map(json.loads, trace.path.read_text().splitlines()))
                self.assertFalse(any(r["kind"] == "runner_graph_execution"
                                     for r in rows))
                self.assertEqual(rows[-1]["native_call_error_count"], 1)

    def test_graph_record_failure_preserves_result_and_clears_parent_context(self):
        fixture, trace = self.graph_wrapper_call(), self.worker_trace()
        parent = SimpleNamespace(frontier_step_id="p", total_num_scheduled_tokens=8)
        worker = SimpleNamespace(frontier_trace=trace)
        original = trace.record
        def record(kind, *args, **kwargs):
            if kind == "runner_graph_execution":
                raise ValueError("observer serialization")
            return original(kind, *args, **kwargs)
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            return fixture.call()
        with patch.object(trace, "record", side_effect=record), \
                patch.object(module.logger, "info",
                             side_effect=RuntimeError("logging")):
            self.assertIs(execute_model(worker, parent), fixture.output)
        self.assertEqual(trace.error, "ValueError")
        before = bytes(trace.records)
        fixture.call()
        self.assertEqual(bytes(trace.records), before)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertTrue(footer["host_evidence_incomplete"])

    def test_graph_return_without_step_identity_keeps_parent_unknown(self):
        fixture, trace = self.graph_wrapper_call(), self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace)
        parent = SimpleNamespace(frontier_step_id=None, total_num_scheduled_tokens=8)
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            return fixture.call()
        self.assertIs(execute_model(worker, parent), fixture.output)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        graph = next(r for r in rows if r["kind"] == "runner_graph_execution")
        self.assertIsNone(graph["parent_id"])
        self.assertIsNone(graph["step_id"])
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

    def test_worker_end_record_failure_still_restores_graph_parent_context(self):
        fixture, trace = self.graph_wrapper_call(), self.worker_trace()
        parent = SimpleNamespace(frontier_step_id="p", total_num_scheduled_tokens=8)
        worker = SimpleNamespace(frontier_trace=trace)
        original = trace.record
        def record(kind, *args, **kwargs):
            if kind == "worker_end":
                raise ValueError("end record")
            return original(kind, *args, **kwargs)
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            return fixture.call()
        with patch.object(trace, "record", side_effect=record), \
                self.assertLogs(module.logger, "ERROR"):
            self.assertIs(execute_model(worker, parent), fixture.output)
        before = bytes(trace.records)
        fixture.call()
        self.assertEqual(bytes(trace.records), before)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["pending_scopes"], 1)
        self.assertTrue(footer["host_evidence_incomplete"])

    def test_graph_capacity_drop_preserves_native_result_and_incomplete_footer(self):
        fixture, trace = self.graph_wrapper_call(), self.worker_trace()
        trace.capacity = 1
        parent = SimpleNamespace(frontier_step_id="p", total_num_scheduled_tokens=8)
        worker = SimpleNamespace(frontier_trace=trace)
        @module.FrontierTrace.on_worker_call
        def execute_model(worker, scheduler_output):
            return fixture.call()
        self.assertIs(execute_model(worker, parent), fixture.output)
        trace.close()
        rows = list(map(json.loads, trace.path.read_text().splitlines()))
        self.assertEqual([r["kind"] for r in rows], ["manifest", "footer"])
        self.assertEqual((rows[-1]["drop_count"], rows[-1]["pending_scopes"]), (3, 1))
        self.assertTrue(rows[-1]["host_evidence_incomplete"])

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
                          row["remote_rank"], row["native_handle_object_id"]),
                         ("decode", "prefill", 3, id(17)))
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

    def test_nixl_opaque_handle_lifetime_records_remain_json_serializable(self):
        class Request:
            remote = SimpleNamespace(request_id="p", engine_id="prefill")

        class nixl_xfer_handle:
            def __str__(self):
                raise AssertionError("A native handle must not be stringified")

            __repr__ = __str__

        cls = module.FrontierTrace
        trace = self.worker_trace()
        trace.capacity = 100000
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        meta, read, handle = Request(), Request(), nixl_xfer_handle()
        cls.bind_nixl_source(SimpleNamespace(connector_worker=worker),
            SimpleNamespace(frontier_step_id="original", kv_connector_metadata=
                            SimpleNamespace(reqs_to_recv={"r": meta})))
        cls.record_nixl_read_source(worker, meta, read)
        descs = SimpleNamespace(shape=(2,))
        with patch.object(module.logger, "exception"):
            for phase in ("prepare_return", "submit_begin", "submit_return"):
                cls.record_nixl_read(worker, phase, "r", "p", "prefill", 0,
                    [[1]], [[2]], descs, descs, handle, read_spec=read)
            cls.record_nixl_completion(worker, "done_observed", "r", handle,
                                       native_state="DONE")
            cls.record_nixl_completion(worker, "release_return", "r", handle)
        self.assertIsNone(trace.error)
        trace.close()
        rows = [row for row in map(json.loads, trace.path.read_text().splitlines())
                if row["kind"] in ("nixl_read", "nixl_completion")]
        self.assertEqual(len(rows), 5)
        self.assertEqual({row["source_step_id"] for row in rows}, {"original"})
        self.assertEqual({row["local_engine_id"] for row in rows}, {"decode"})
        self.assertEqual({row["remote_engine_id"] for row in rows}, {"prefill"})
        self.assertNotEqual(rows[0]["handle_incarnation"], "unknown")
        self.assertEqual(len({row["handle_incarnation"] for row in rows}), 1)
        self.assertTrue(all(row["native_handle_object_id"] == id(handle)
                            and row["process_instance"] ==
                            trace.identity["process_instance"] for row in rows))
        self.assertTrue(all("native_handle" not in row for row in rows))
        self.assertEqual(trace.nixl_transfers, {})

    def test_unproven_prepare_never_recovers_through_numeric_reuse(self):
        class Request:
            remote = SimpleNamespace(request_id="p", engine_id="prefill")
        cls = module.FrontierTrace
        for capacity in (1, 100000):
            handle = object()
            trace = self.worker_trace()
            trace.capacity = capacity
            worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
            descs = SimpleNamespace(shape=(1,))
            cls.record_nixl_read(worker, "prepare_return", "r", "p", "prefill", 0,
                [[1]], [[2]], descs, descs, handle)
            cls.record_nixl_completion(worker, "failure_cleanup_begin", "r", handle)
            trace.capacity = 100000
            meta, read = Request(), Request()
            cls.bind_nixl_source(SimpleNamespace(connector_worker=worker),
                SimpleNamespace(frontier_step_id="later", kv_connector_metadata=
                                SimpleNamespace(reqs_to_recv={"r": meta})))
            cls.record_nixl_read_source(worker, meta, read)
            cls.record_nixl_read(worker, "prepare_return", "r", "p", "prefill", 0,
                [[1]], [[2]], descs, descs, handle, read_spec=read)
            cls.record_nixl_completion(worker, "done_observed", "r", handle)
            trace.close()
            rows = list(map(json.loads, trace.path.read_text().splitlines()))
            self.assertEqual(rows[-2]["handle_incarnation"], "unknown")

    def test_worker_footer_counts_handles_not_groups_or_readiness(self):
        trace = self.worker_trace()
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode")
        cls = module.FrontierTrace
        for handle in (7, 8):
            cls.record_nixl_read(worker, "prepare_return", "r", "p", "prefill", 0,
                [[1], [2]], [[3], [4]], SimpleNamespace(shape=(2,)),
                SimpleNamespace(shape=(2,)), handle)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual((footer["nixl_pending_valid_count"],
                          footer["nixl_pending_unresolved_count"],
                          footer["nixl_prepare_unobserved"]), (0, 2, False))
        self.assertTrue(footer["host_evidence_incomplete"])
        self.assertFalse(footer["run_verified"])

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

    def batch_queue_engine(self, outputs, *, capacity=2, trace=True):
        """Execute the real queue method with CPU futures and scheduler inputs."""
        import ast
        from collections import deque
        from concurrent.futures import Future
        from contextlib import nullcontext
        from typing import cast
        path = source.parent / "engine/core.py"
        body = next(n for n in ast.walk(ast.parse(path.read_text()))
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "step_with_batch_queue")
        body.returns = None
        namespace = dict(FrontierTrace=module.FrontierTrace, cast=cast,
                         Future=Future, ModelRunnerOutput=object)
        exec(compile(ast.Module([body], []), str(path), "exec"), namespace)
        recorder = module.FrontierTrace(self.inputs, 0) if trace else None
        if recorder is not None:
            recorder.capacity = 100000
        pending, calls = list(outputs), []
        results = {id(output): object() for output in outputs}
        execution, sampling = {}, {}
        for output in outputs:
            execution[id(output)], sampling[id(output)] = Future(), Future()
            execution[id(output)].set_result(None)
            sampling[id(output)].set_result(results[id(output)])
        def schedule(throttle):
            output = pending.pop(0)
            calls.append(("schedule", output))
            return output
        def execute(output, **kwargs):
            calls.append(("execute", output))
            return execution[id(output)]
        def sample(output, **kwargs):
            calls.append(("sample", output))
            return sampling[id(output)]
        def update(output, result):
            self.assertIs(result, results[id(output)])
            calls.append(("update", output))
            return result
        engine = SimpleNamespace(frontier_trace=recorder,
            batch_queue=deque(maxlen=capacity), batch_queue_size=capacity,
            scheduler=SimpleNamespace(has_requests=lambda: bool(pending),
                schedule=schedule, get_grammar_bitmask=lambda output: output,
                update_from_output=update),
            model_executor=SimpleNamespace(execute_model=execute,
                                           sample_tokens=sample),
            is_ec_consumer=True, is_pooling_model=False, check_for_draft_tokens=False,
            _should_throttle_prefills=lambda: False,
            capture_iteration_details=nullcontext, log_error_detail=nullcontext,
            _process_aborts_queue=lambda: None,
            _attach_iteration_details=lambda *args: None)
        engine.step = namespace["step_with_batch_queue"].__get__(engine)
        return engine, calls, execution, sampling, results

    def test_batch_queue_capacity_fifo_and_waits_join_actual_scheduled_outputs(self):
        from itertools import count
        outputs = [SimpleNamespace(frontier_step_id=None,
            total_num_scheduled_tokens=32, num_scheduled_tokens={"request": 32},
            pending_structured_output_tokens=False) for _ in range(3)]
        engine, calls, _, _, results = self.batch_queue_engine(outputs)
        with patch.object(module.time, "monotonic_ns", side_effect=count(100, 10)):
            self.assertEqual(engine.step(), (None, True))
            for output in outputs:
                self.assertIs(engine.step()[0], results[id(output)])
        self.assertEqual([output for kind, output in calls if kind == "update"],
                         outputs)
        engine.frontier_trace.close()
        rows = [json.loads(r) for r in
                engine.frontier_trace.path.read_text().splitlines()]
        queue = [r for r in rows if r["kind"] == "engine_batch_queue"]
        appended = [r for r in queue if r["phase"] == "append"]
        ids = [output.frontier_step_id for output in outputs]
        self.assertEqual([r["queued_step_ids"] for r in appended],
                         [[ids[0]], ids[:2], ids[1:]])
        self.assertEqual([r["queue_occupancy"] for r in appended], [1, 2, 2])
        self.assertTrue(all(r["queue_capacity"] == 2 for r in queue))
        entered = [r for r in queue if r["phase"] == "schedule_begin"]
        schedules = [r for r in rows if r["kind"] == "schedule"]
        self.assertEqual([r["queue_schedule_begin_sequence"] for r in schedules],
                         [r["sequence"] for r in entered])
        self.assertEqual([r["queue_occupancy"] for r in entered], [0, 1, 1])
        self.assertEqual(entered[1]["queued_step_ids"][0], appended[0]["step_id"])
        self.assertEqual((appended[0]["time_ns"], entered[1]["time_ns"]), (130, 140))
        domain = f"{rows[0]['process_instance']}:monotonic"
        self.assertTrue(all(r["clock_domain"] == domain for r in queue))
        for phase in ("wait_begin", "wait_return"):
            waits = [r for r in queue if r["phase"] == phase]
            self.assertEqual([r["step_id"] for r in waits], ids)
            self.assertEqual([r["queued_step_ids"] for r in waits],
                             [[ids[1]], [ids[2]], []])
            self.assertTrue(all(r["wait_for"] == "output" for r in waits))
        for kind in ("submit", "consume", "scheduler_update_begin",
                     "scheduler_update_end"):
            self.assertEqual([r["step_id"] for r in rows if r["kind"] == kind], ids)
        self.assertTrue(rows[-1]["engine_trace_complete"])
        self.assertFalse(rows[-1]["run_verified"])

    def test_batch_queue_wait_failure_preserves_original_exception_and_fallback(self):
        from concurrent.futures import Future
        for failure_at in ("output", "execute", "neither"):
            with self.subTest(failure_at=failure_at):
                output = SimpleNamespace(frontier_step_id=None,
                    total_num_scheduled_tokens=32, num_scheduled_tokens={"r": 32},
                    pending_structured_output_tokens=False)
                engine, _, execution, sampling, _ = self.batch_queue_engine([output])
                failure = RuntimeError("native future")
                sample, execute = Future(), Future()
                if failure_at == "output":
                    sample.set_exception(failure)
                else:
                    sample.set_result(None)
                if failure_at == "execute":
                    execute.set_exception(failure)
                else:
                    execute.set_result(None)
                sampling[id(output)], execution[id(output)] = sample, execute
                with patch.object(execute, "result", wraps=execute.result) as waited:
                    self.assertEqual(engine.step(), (None, True))
                    with self.assertRaises(RuntimeError) as raised:
                        engine.step()
                if failure_at == "neither":
                    self.assertEqual(str(raised.exception), "unexpected error")
                else:
                    self.assertIs(raised.exception, failure)
                self.assertEqual(waited.call_count, int(failure_at != "output"))
                engine.frontier_trace.close(type(raised.exception).__name__)
                rows = [json.loads(r) for r in
                        engine.frontier_trace.path.read_text().splitlines()]
                phases = [(r["phase"], r["wait_for"]) for r in rows
                    if r["kind"] == "engine_batch_queue" and "wait_for" in r]
                expected = [("wait_begin", "output")]
                if failure_at != "output":
                    expected += [("wait_return", "output"),
                                 ("wait_begin", "execute_model_failure")]
                if failure_at == "neither":
                    expected += [("wait_return", "execute_model_failure")]
                self.assertEqual(phases, expected)
                self.assertFalse(any(r["kind"] == "consume" for r in rows))
                self.assertFalse(rows[-1]["engine_trace_complete"])

    def test_batch_queue_deferred_append_uses_new_output_after_prior_update(self):
        outputs = [SimpleNamespace(frontier_step_id=None,
            total_num_scheduled_tokens=32, num_scheduled_tokens={"r": 32},
            pending_structured_output_tokens=pending) for pending in (False, True)]
        engine, calls, _, _, results = self.batch_queue_engine(outputs)
        self.assertEqual(engine.step(), (None, True))
        self.assertIs(engine.step()[0], results[id(outputs[0])])
        self.assertEqual([(kind, output) for kind, output in calls
                          if kind in ("update", "sample")],
                         [("sample", outputs[0]), ("update", outputs[0]),
                          ("sample", outputs[1])])
        self.assertIs(engine.step()[0], results[id(outputs[1])])
        engine.frontier_trace.close()
        rows = [json.loads(r) for r in
                engine.frontier_trace.path.read_text().splitlines()]
        deferred = next(r for r in rows if r.get("phase") == "append_deferred")
        self.assertEqual(deferred["step_id"], outputs[1].frontier_step_id)
        self.assertEqual(deferred["queued_step_ids"], [outputs[1].frontier_step_id])
        self.assertEqual(deferred["queue_occupancy"], 1)
        prior_update = next(r for r in rows if r["kind"] == "scheduler_update_end")
        self.assertEqual(prior_update["step_id"], outputs[0].frontier_step_id)
        self.assertLess(prior_update["sequence"], deferred["sequence"])

    def test_batch_queue_native_capacity_and_disabled_observer_preserve_execution(self):
        from concurrent.futures import Future
        for observed in (False, True):
            for pooling, tokens in ((False, 0), (True, 32), (False, 32)):
                with self.subTest(observed=observed, pooling=pooling, tokens=tokens):
                    output = SimpleNamespace(frontier_step_id=None,
                        total_num_scheduled_tokens=tokens,
                        num_scheduled_tokens={"r": tokens},
                        pending_structured_output_tokens=False)
                    engine, calls, execution, _, results = self.batch_queue_engine(
                        [output], capacity=3, trace=observed)
                    engine.is_pooling_model = pooling
                    if pooling or not tokens:
                        future = Future()
                        future.set_result(results[id(output)])
                        execution[id(output)] = future
                    with (patch.object(module.FrontierTrace, "record_batch_queue",
                          wraps=module.FrontierTrace.record_batch_queue) as record,
                          patch.object(module.time, "monotonic_ns",
                              **({"return_value": 11} if observed else
                                 {"side_effect": AssertionError("Disabled clock")}))):
                        first = engine.step()
                        actual = first[0] if first[0] is not None else engine.step()[0]
                    self.assertIs(actual, results[id(output)])
                    self.assertEqual(record.called, observed)
                    self.assertEqual([kind for kind, _ in calls].count("sample"),
                                     int(not pooling and bool(tokens)))
                    self.assertEqual(engine.step(), (None, False))
                    if observed:
                        engine.frontier_trace.close()
                        rows = [json.loads(r) for r in
                                engine.frontier_trace.path.read_text().splitlines()]
                        queue = [r for r in rows if r["kind"] == "engine_batch_queue"]
                        self.assertTrue(queue)
                        self.assertTrue(all(r["queue_capacity"] == 3 for r in queue))
                        self.assertTrue(rows[-1]["engine_trace_complete"])

    def test_batch_queue_record_faults_and_drops_preserve_native_results(self):
        from concurrent.futures import Future
        for fault in ("record", "logging", "serialization", "drop"):
            for native_error in (False, True):
                with self.subTest(fault=fault, native_error=native_error):
                    output = SimpleNamespace(frontier_step_id=None,
                        total_num_scheduled_tokens=32, num_scheduled_tokens={"r": 32},
                        pending_structured_output_tokens=False)
                    engine, _, _, sampling, results = self.batch_queue_engine([output])
                    trace, failure = engine.frontier_trace, RuntimeError("native")
                    if native_error:
                        future = Future()
                        future.set_exception(failure)
                        sampling[id(output)] = future
                    if fault == "drop":
                        trace.capacity = 1
                    original = trace.record
                    def record(kind, *args, **kwargs):
                        if (kind == "engine_batch_queue"
                                and fault in ("record", "logging")):
                            raise ValueError("Observer record")
                        return original(kind, *args, **kwargs)
                    encode = module.json.dumps
                    def dumps(row, *args, **kwargs):
                        if (row.get("kind") == "engine_batch_queue"
                                and fault == "serialization"):
                            raise ValueError("Queue serialization")
                        return encode(row, *args, **kwargs)
                    with (patch.object(trace, "record", side_effect=record),
                          patch.object(module.json, "dumps", side_effect=dumps),
                          patch.object(module.logger, "exception",
                              side_effect=RuntimeError("Error logging")),
                          patch.object(module.logger, "info",
                              side_effect=(RuntimeError("Diagnostic logging")
                                           if fault == "logging" else None))):
                        self.assertEqual(engine.step(), (None, True))
                        if native_error:
                            with self.assertRaises(RuntimeError) as raised:
                                engine.step()
                            self.assertIs(raised.exception, failure)
                        else:
                            self.assertIs(engine.step()[0], results[id(output)])
                    trace.close("RuntimeError" if native_error else None)
                    footer = json.loads(trace.path.read_text().splitlines()[-1])
                    self.assertTrue(footer["drop_count"] or footer["observer_error"])
                    self.assertFalse(footer["engine_trace_complete"])
                    self.assertFalse(footer["run_verified"])

    def test_engine_update_boundaries_follow_consumed_output_and_native_return(self):
        import ast
        from contextlib import nullcontext
        class Output(SimpleNamespace):
            def __getattr__(self, key):
                raise AssertionError(f"Unexpected detailed source read: {key}")
        path = source.parent / "engine/core.py"
        bodies = {n.name: n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n, ast.FunctionDef)
                  and n.name in ("step", "step_with_batch_queue")}
        for name, body in bodies.items():
            first_context = next(i for i, n in enumerate(body.body)
                                 if isinstance(n, ast.With))
            body.body = body.body[first_context - (name != "step"):]
            body.returns = None
            for fault in ("normal", "native", "clean", "drop", "observer"):
                with (tempfile.TemporaryDirectory() as directory,
                      patch("uuid.uuid4", return_value=SimpleNamespace(hex="engine"))):
                    trace = (None if fault == "clean" else module.FrontierTrace(
                        dict(self.inputs, output_dir=directory), 0))
                    if fault == "drop":
                        trace.capacity = 1
                    consumed = Output(frontier_step_id="original",
                                      total_num_scheduled_tokens=1)
                    result, model_output = object(), object()
                    failure = RuntimeError("native")
                    future = SimpleNamespace(result=lambda: model_output)
                    def update(output, model):
                        self.assertIs(output, consumed)
                        self.assertIs(model, model_output)
                        clock.return_value = 20
                        if fault == "native":
                            raise failure
                        return result
                    engine = SimpleNamespace(frontier_trace=trace,
                        scheduler=SimpleNamespace(update_from_output=update),
                        capture_iteration_details=nullcontext,
                        log_error_detail=nullcontext,
                        _process_aborts_queue=lambda: None,
                        _attach_iteration_details=lambda *args: None)
                    namespace = dict(future=future, model_executed=False,
                        FrontierTrace=module.FrontierTrace,
                        scheduler_output=consumed if name == "step" else object(),
                        batch_queue=[(future, consumed, future)],
                        deferred_scheduler_output=None)
                    engine.batch_queue = namespace["batch_queue"]
                    engine.batch_queue_size = 2
                    exec(compile(ast.Module([body], []), str(path), "exec"), namespace)
                    serialization = (patch("json.dumps", side_effect=ValueError)
                                     if fault == "observer" else nullcontext())
                    with (patch("time.monotonic_ns", return_value=10) as clock,
                          serialization):
                        if fault == "native":
                            with self.assertRaises(RuntimeError) as raised:
                                namespace[name](engine)
                            self.assertIs(raised.exception, failure)
                        else:
                            self.assertIs(namespace[name](engine)[0], result)
                    if trace is None:
                        continue
                    trace.close()
                    rows = [json.loads(r) for r in trace.path.read_text().splitlines()]
                    boundaries = [(r["kind"], r["step_id"],
                                   r["clock_domain"], r["time_ns"])
                        for r in rows if r["kind"].startswith("scheduler_update_")]
                    expected = [("scheduler_update_begin", "original",
                                 "engine:monotonic", 10)]
                    if fault == "normal":
                        expected.append(("scheduler_update_end", "original",
                                         "engine:monotonic", 20))
                    if fault in ("drop", "observer"):
                        expected = []
                        self.assertTrue(rows[-1]["drop_count"] or
                                        rows[-1]["observer_error"])
                    self.assertEqual(boundaries, expected)
    def nixl_native_worker(self):
        import ast
        from collections import defaultdict
        from functools import partial
        from queue import SimpleQueue
        class Request:
            remote = SimpleNamespace(request_id="p", engine_id="prefill")
            remote_rank = 0
            local_block_ids, remote_block_ids = [[1, 2], [3]], [[4, 5], [6]]
        descs = type("Descriptors", (list,), {"shape": (3,)})([0, 1, 2])
        trace = self.worker_trace()
        trace.capacity = 100000
        info = SimpleNamespace(remote_block_size=1,
                               remote_physical_blocks_per_logical=1)
        worker = SimpleNamespace(frontier_trace=trace, engine_id="decode", world_size=1,
            state="DONE", faults={}, handles=iter((object(), object())),
            calls=[], failures=[],
            _is_hma_required=False, _recving_metadata={"r": Request()},
            _invalid_block_ids=SimpleQueue(), _failed_recv_reqs=SimpleQueue(),
            _recving_transfers=defaultdict(list),
            _physical_blocks_per_logical_kv_block=1,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[0, 1]),
            dst_num_blocks={"decode": 10, "prefill": 10},
            _remote_agents={"prefill": {(0, 0): "agent"}},
            transfer_topo=SimpleNamespace(get_engine_info=lambda _: info,
                                         block_size_ratio=lambda _: 1))
        def call(name, *args, **kwargs):
            worker.calls.append(name)
            if name in worker.faults:
                raise worker.faults[name]
            if name == "prepare":
                return next(worker.handles)
            return worker.state if name == "check" else None
        worker.nixl_wrapper = SimpleNamespace(**{
            name: partial(call, label) for name, label in
            (("check_xfer_state", "check"), ("get_xfer_telemetry", "telemetry"),
             ("release_xfer_handle", "release"), ("make_prepped_xfer", "prepare"),
             ("transfer", "submit"), ("send_notif", "notify"))})
        worker.xfer_stats = SimpleNamespace(record_transfer=partial(call, "statistics"),
            record_failed_transfer=partial(call, "failed_statistics"))
        worker._log_failure = lambda **kw: worker.failures.append(kw)
        worker._apply_prefix_caching = lambda **kw: (kw["decode_block_ids"],
                                                    kw["prefill_block_ids"])
        worker._compute_desc_ids = lambda **kw: descs
        root = source.parents[1] / "distributed/kv_transfer/kv_connector/v1/nixl"
        for filename, names in (("base_worker.py", ("_pop_done_transfers",
            "_handle_failed_transfer")), ("pull_worker.py", ("_read_blocks",))):
            path = root / filename
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.FunctionDef) and node.name in names:
                    ns = {"FrontierTrace": module.FrontierTrace, "ReadSpec": Request}
                    exec(compile(ast.Module([node], []), str(path), "exec"), ns)
                    setattr(worker, node.name, ns[node.name].__get__(worker))
        read, cls = Request(), module.FrontierTrace
        cls.bind_nixl_source(SimpleNamespace(connector_worker=worker),
            SimpleNamespace(frontier_step_id="original", kv_connector_metadata=
                            SimpleNamespace(reqs_to_recv=worker._recving_metadata)))
        cls.record_nixl_read_source(worker, worker._recving_metadata["r"], read)
        return worker, read

    nixl_footer_fields = ("nixl_pending_valid_count", "nixl_pending_unresolved_count",
                          "nixl_prepare_unobserved")
    def nixl_native_rows(self, worker):
        worker.frontier_trace.close()
        return [json.loads(r) for r in
                worker.frontier_trace.path.read_text().splitlines()]

    def test_native_opaque_handle_reuse_keeps_object_and_new_incarnation(self):
        worker, read = self.nixl_native_worker()
        handle = object()
        worker.handles = iter((handle, handle))
        with patch.object(worker.nixl_wrapper, "transfer",
                          wraps=worker.nixl_wrapper.transfer) as transfer:
            for _ in range(2):
                worker._read_blocks(read, "prefill", "r", "p", 11, 12)
                self.assertIs(worker._recving_transfers["r"][0], handle)
                self.assertIs(transfer.call_args.args[0], handle)
                worker.state = "PROC"
                self.assertEqual(worker._pop_done_transfers(
                    worker._recving_transfers), set())
                self.assertIs(worker._recving_transfers["r"][0], handle)
                worker.state = "DONE"
                self.assertEqual(worker._pop_done_transfers(
                    worker._recving_transfers), {"r"})
                self.assertEqual(worker._recving_transfers, {})
                self.assertEqual(worker.frontier_trace.nixl_transfers, {})
        self.assertEqual(worker.calls, 2 * ["prepare", "submit", "check", "check",
                                           "telemetry", "statistics", "release"])
        rows = self.nixl_native_rows(worker)
        events = [row for row in rows if row["kind"] in
                  ("nixl_read", "nixl_completion")]
        prepares = [row for row in events if row["phase"] == "prepare_return"]
        self.assertEqual(len(prepares), 2)
        self.assertNotEqual(prepares[0]["handle_incarnation"],
                            prepares[1]["handle_incarnation"])
        for row in events:
            expected = None if row["phase"] == "prepare_begin" else id(handle)
            self.assertEqual(row["native_handle_object_id"], expected)
            self.assertEqual(row["source_step_id"], "original")
        self.assertIsNone(rows[-1]["observer_error"])

    def test_native_completion_faults_preserve_order_pending_and_exception(self):
        cases = (
            ("DONE", "", "check telemetry statistics release",
             "done_observed release_return", (0, 0), False),
            ("PROC", "", "check", "", (1, 0), False),
            ("DONE", "telemetry", "check telemetry release failed_statistics",
             "done_observed completion_exception failure_cleanup_begin", (0, 1), False),
            ("DONE", "statistics", "check telemetry statistics release "
             "failed_statistics", "done_observed completion_exception "
             "failure_cleanup_begin", (0, 1), False),
            ("DONE", "release", "check telemetry statistics release release",
             "done_observed completion_exception failure_cleanup_begin", (0, 1), True),
            ("DONE", "check", "check release failed_statistics",
             "completion_exception failure_cleanup_begin", (0, 1), False),
            ("ERR", "", "check release failed_statistics",
             "state_failed failure_cleanup_begin", (0, 1), False),
            ("DONE", "check failed_statistics", "check release failed_statistics",
             "completion_exception failure_cleanup_begin", (0, 1), True))
        for state, faults, calls, phases, pending, propagated in cases:
            with self.subTest(state=state, faults=faults):
                worker, read = self.nixl_native_worker()
                worker._read_blocks(read, "prefill", "r", "p", 11, 12)
                worker.calls.clear()
                failure, worker.state = RuntimeError("Native operation failed"), state
                worker.faults = dict.fromkeys(faults.split(), failure)
                if propagated:
                    with self.assertRaises(RuntimeError) as raised:
                        worker._pop_done_transfers(worker._recving_transfers)
                    self.assertIs(raised.exception, failure)
                else:
                    done = worker._pop_done_transfers(worker._recving_transfers)
                    self.assertEqual(done, set() if state == "PROC" else {"r"})
                self.assertEqual(worker.calls, calls.split())
                if faults or state == "ERR":
                    self.assertEqual(worker._failed_recv_reqs.get_nowait(), "r")
                    self.assertEqual(worker._invalid_block_ids.get_nowait(), {1, 2})
                    if faults:
                        self.assertIs(worker.failures[-1]["error"], failure)
                rows = self.nixl_native_rows(worker)
                events = [r for r in rows if r["kind"] == "nixl_completion"]
                self.assertEqual([r["phase"] for r in events], phases.split())
                lifetime = rows[4]["handle_incarnation"]
                self.assertNotEqual(lifetime, "unknown")
                for event in events:
                    self.assertEqual((event["source_step_id"],
                        event["handle_incarnation"], event["parent_id"]),
                        ("original", lifetime, None))
                    if event["phase"] == "completion_exception":
                        self.assertEqual((event["native_state"], event["native_error"]),
                                         (None, "RuntimeError"))
                self.assertEqual(tuple(rows[-1][k] for k in self.nixl_footer_fields),
                                 (*pending, False))
    def test_native_read_prefix_setup_errors_and_source_copy_fault(self):
        cases = (("prefix", "notify", "", (0, 0, False)),
            ("prepare", "prepare failed_statistics",
             "prepare_begin setup_error failure_cleanup_begin", (0, 0, False)),
            ("submit", "prepare submit release failed_statistics", "prepare_begin "
             "prepare_return submit_begin setup_error failure_cleanup_begin",
             (0, 1, False)),
            ("copy", "prepare submit check release failed_statistics prepare submit",
             "completion_exception failure_cleanup_begin prepare_begin prepare_return "
             "submit_begin submit_return", (0, 1, True)))
        for case, calls, phases, pending in cases:
            with self.subTest(case=case):
                worker, read = self.nixl_native_worker()
                failure = RuntimeError("Native setup failed")
                worker.faults = {case: failure} if case in ("prepare", "submit") else {}
                if case == "prefix":
                    read.local_block_ids, read.remote_block_ids = [], []
                if case == "copy":
                    with patch.object(module, "dict", side_effect=MemoryError,
                                      create=True):
                        worker._read_blocks(read, "prefill", "r", "p", 11, 12)
                    worker.faults = {"check": failure}
                    worker._pop_done_transfers(worker._recving_transfers)
                    worker.faults, worker.handles = {}, iter((7,))
                self.assertIsNone(worker._read_blocks(
                    read, "prefill", "r", "p", 11, 12))
                self.assertEqual(worker.calls, calls.split())
                rows = self.nixl_native_rows(worker)
                events = [r for r in rows if r.get("phase") is not None]
                self.assertEqual([r["phase"] for r in events], phases.split())
                if case == "copy":
                    self.assertEqual([r["handle_incarnation"] for r in events],
                                     ["unknown"] * len(events))
                    self.assertEqual(rows[-1]["observer_error"], "MemoryError")
                self.assertEqual(tuple(rows[-1][k] for k in self.nixl_footer_fields),
                                 pending)

    def test_startup_load_peak_is_retained_before_native_profiler_exit(self):
        import ast
        from contextlib import contextmanager
        trace = module.FrontierTrace(dict(self.inputs, capacity_bytes=4194304,
            startup_memory=dict(records=12, bytes=65536)), 1)
        calls, stats = [], dict.fromkeys(("allocated_bytes.all.current",
            "allocated_bytes.all.peak", "reserved_bytes.all.current",
            "reserved_bytes.all.peak"), 100)
        @contextmanager
        def profiler():
            calls.append("entry")
            yield SimpleNamespace(consumed_memory=25)
            calls.append("exit")
            stats["allocated_bytes.all.peak"] = 100
        def load(**kwargs):
            calls.append("load")
            stats["allocated_bytes.all.peak"] = 900
            return object()
        def counters(device):
            self.assertEqual(device, "cuda:3")
            calls.append("counters")
            return stats
        torch = SimpleNamespace(accelerator=SimpleNamespace(memory_stats=counters),
            cuda=SimpleNamespace(OutOfMemoryError=MemoryError))
        runner = SimpleNamespace(frontier_trace=trace, device="cuda:3",
            parallel_config=SimpleNamespace(enable_eplb=False), load_config=object(),
            vllm_config=object(), model_config=object(), lora_config=None,
            _setup_eagle3_aux_hidden_state_outputs=lambda: None)
        path = source.parent / "worker/gpu_model_runner.py"
        body = next(n for n in ast.walk(ast.parse(path.read_text()))
                    if isinstance(n, ast.FunctionDef) and n.name == "load_model")
        body.body = [next(n for n in body.body if isinstance(n, ast.Try))]
        body.decorator_list, body.returns = [], None
        ns = dict(DeviceMemoryProfiler=profiler, torch=torch, time=module.time,
            get_model_loader=lambda _: SimpleNamespace(load_model=load),
            get_mixture_of_experts_model=lambda _: None,
            FrontierTrace=module.FrontierTrace)
        exec(compile(ast.Module([body], []), str(path), "exec"), ns)
        with patch.dict("sys.modules", torch=torch):
            ns["load_model"](runner)
        trace.close()
        rows = [json.loads(r) for r in trace.path.read_text().splitlines()]
        self.assertEqual([r.get("label") for r in rows[1:-1]],
                         ["load_begin", "load_pre_exit", "load_return"])
        self.assertEqual(rows[2]["allocator"]["allocated_bytes.all.peak"], 900)
        self.assertEqual(calls, ["entry", "counters", "load", "counters", "exit"])
        self.assertEqual(runner.model_memory_usage, 25)

    def test_startup_limits_and_errors_are_visible_without_clean_reads(self):
        cls = module.FrontierTrace
        cls.record_startup(SimpleNamespace(frontier_trace=None), "load_begin",
                           counters=True, value=lambda: self.fail("Clean read"))
        for fault in ("read", "counter", "encode", "subcap", "shared", "duplicate"):
            trace = cls(dict(self.inputs, startup_memory=dict(records=12, bytes=65536),
                             capacity_bytes=4194304), 0)
            trace.startup_bytes = 65536 if fault == "subcap" else 0
            trace.capacity = 1 if fault == "shared" else trace.capacity
            def value():
                if fault == "read":
                    raise RuntimeError("Scalar read")
                return object() if fault == "encode" else 1
            with patch.dict("sys.modules", torch=object()):
                cls.record_startup(SimpleNamespace(frontier_trace=trace), "load_return",
                                   counters=fault == "counter", value=value)
            if fault == "duplicate":
                cls.record_startup(SimpleNamespace(frontier_trace=trace), "load_return")
            trace.close()
            footer = json.loads(trace.path.read_text().splitlines()[-1])
            self.assertTrue(footer["drop_count"] or footer["observer_error"])

    def test_scheduler_reservation_and_wait_observe_actual_native_bodies(self):
        import ast
        from enum import Enum
        path = source.parent / "core/sched/scheduler.py"
        tree = ast.parse(path.read_text())
        allocation = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                          and isinstance(n.value, ast.Call)
                          and any(k.arg == "delay_cache_blocks"
                                  for k in n.value.keywords))
        owner = next(n for n in ast.walk(tree)
                     if isinstance(getattr(n, "body", None), list)
                     and allocation in n.body)
        index = owner.body.index(allocation)
        wait = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == "load_kv_async"
                    and isinstance(n.body[0], ast.Assign)
                    and ast.unparse(n.body[0].targets[0]) == "request.status")
        status = Enum("Status", "WAITING WAITING_FOR_REMOTE_KVS")
        faults = (None, "off", "record", "read", "capacity", "native")
        for fault, allocated in product(faults, (False, True)):
            with self.subTest(fault=fault, allocated=allocated):
                trace = module.FrontierTrace(self.inputs, 0)
                trace.capacity = 1 if fault == "capacity" else 100000
                blocks = SimpleNamespace(blocks=([], [])) if allocated else None
                owned = SimpleNamespace(blocks=([
                    SimpleNamespace(block_id=2, ref_cnt=1)], []))
                request = type("Request", (), {})()
                request.__dict__.update(request_id="d", status=status.WAITING,
                    num_computed_tokens=0, kv_transfer_params=dict(
                        remote_engine_id="p-engine", remote_request_id="p"))
                calls, skipped = [], []
                native_error = RuntimeError("native allocation")
                def allocate(*args, **kwargs):
                    calls.append((args, kwargs))
                    if fault == "native":
                        raise native_error
                    return blocks
                pool = SimpleNamespace(num_gpu_blocks=5,
                    free_block_queue=SimpleNamespace(
                        num_free_blocks=3 if allocated else 4))
                scheduler = SimpleNamespace(
                    frontier_trace=None if fault == "off" else trace,
                    connector=SimpleNamespace(engine_id="d-engine"),
                    kv_cache_manager=SimpleNamespace(
                        block_pool=object() if fault == "read" else pool,
                        get_blocks=lambda request_id: owned,
                        allocate_slots=allocate),
                    sched_step_seq=7, processed_step_seq=6, running=[],
                    scheduler_reserve_full_isl=False, _inflight_prefills=set(),
                    needs_kv_cache_zeroing=False)
                namespace = dict(self=scheduler, request=request, load_kv_async=True,
                    num_new_tokens=0, num_new_local_computed_tokens=0,
                    new_computed_blocks=object(), effective_lookahead_tokens=0,
                    num_external_computed_tokens=8, num_encoder_tokens=0,
                    reserved_blocks=1, num_computed_tokens=8, RequestStatus=status,
                    step_skipped_waiting=SimpleNamespace(
                        prepend_request=skipped.append),
                    FrontierTrace=module.FrontierTrace)
                function = ast.parse("def allocate_request():\n    pass").body[0]
                function.body = owner.body[index:index + 2] + [
                    ast.Return(ast.Name("new_blocks", ast.Load()))]
                function2 = ast.parse("def wait_for_remote():\n    pass").body[0]
                function2.body = wait.body[:-1]
                exec(compile(ast.fix_missing_locations(ast.Module(
                    [function, function2], [])), str(path), "exec"), namespace)
                recording = (patch.object(trace, "record",
                             side_effect=RuntimeError("observer"))
                             if fault == "record" else
                             patch.object(trace, "record", wraps=trace.record))
                with recording:
                    if fault == "native":
                        with self.assertRaises(RuntimeError) as raised:
                            namespace["allocate_request"]()
                        self.assertIs(raised.exception, native_error)
                    else:
                        self.assertIs(namespace["allocate_request"](), blocks)
                        if allocated:
                            namespace["wait_for_remote"]()
                self.assertEqual(len(calls), 1)
                self.assertIs(calls[0][0][0], request)
                self.assertEqual(calls[0][1]["reserved_blocks"], 1)
                self.assertTrue(calls[0][1]["delay_cache_blocks"])
                self.assertEqual(skipped,
                    [request] if allocated and fault != "native" else [])
                rows = list(map(json.loads, trace.records.splitlines()))
                if fault is None:
                    self.assertEqual([r["phase"] for r in rows],
                        ["remote_reservation", "remote_wait"] if allocated
                        else ["remote_reservation"])
                    self.assertEqual(rows[0]["allocated"], allocated)
                    self.assertEqual(rows[0]["new_block_ids"],
                                     [[], []] if allocated else None)
                    if allocated:
                        self.assertEqual(rows[0]["block_ids"], [[2], []])
                        self.assertEqual(rows[0]["block_ref_counts"], [[1], []])
                    else:
                        self.assertNotIn("block_ids", rows[0])
                    self.assertEqual(rows[0]["free_blocks"], 3 if allocated else 4)
                    self.assertEqual(rows[0]["remote_request_id"], "p")
                    self.assertEqual(rows[0]["sched_step_seq"], 7)
                    self.assertIsNone(rows[0]["parent_id"])
                    self.assertNotIn("step_id", rows[0])
                    if allocated:
                        self.assertEqual(rows[1]["request_status"],
                                         "WAITING_FOR_REMOTE_KVS")
                        self.assertEqual(rows[1]["num_computed_tokens"], 8)
                else:
                    self.assertEqual(rows, [])
                    if fault == "record":
                        self.assertEqual(trace.error, "RuntimeError")
                    if fault == "read":
                        self.assertEqual(trace.error, "AttributeError")
                    if fault == "capacity":
                        self.assertGreater(trace.drops, 0)

    def release_scheduler(self, trace, *, delayed=False, native_error=None):
        import ast
        from collections import deque
        from typing import Any
        names = ("_free_request", "_free_blocks", "_free_request_blocks",
                 "_drain_deferred_frees", "_update_from_kv_xfer_finished")
        path = source.parent / "core/sched/scheduler.py"
        bodies = [n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n, ast.FunctionDef) and n.name in names]
        request = SimpleNamespace(request_id="p", last_sched_seq=7,
            kv_transfer_params={}, num_computed_tokens=8,
            status=SimpleNamespace(name="FINISHED_LENGTH_CAPPED"),
            is_finished=lambda: True)
        blocks = [SimpleNamespace(block_id=i, ref_cnt=1) for i in (2, 3)]
        pool = SimpleNamespace(num_gpu_blocks=5,
            free_block_queue=SimpleNamespace(num_free_blocks=2))
        calls, metadata = [], {"remote_request_id": "p"}
        def free_blocks(items):
            items = list(items)
            calls.append(items)
            if native_error is not None:
                raise native_error
            for block in items:
                block.ref_cnt -= 1
                pool.free_block_queue.num_free_blocks += block.ref_cnt == 0
        def free(actual_request):
            self.assertIs(actual_request, request)
            free_blocks(reversed(blocks))
        pool.free_blocks = free_blocks
        scheduler = SimpleNamespace(frontier_trace=trace, requests={"p": request},
            defer_block_free=True, sched_step_seq=7, processed_step_seq=7,
            deferred_frees=deque(), _inflight_prefills=SimpleNamespace(
                discard=lambda actual: self.assertIs(actual, request)),
            _connector_finished=lambda actual: (delayed, metadata),
            ec_connector=None, encoder_cache_manager=SimpleNamespace(
                free=lambda actual: self.assertIs(actual, request)),
            finished_req_ids=set(), finished_req_ids_dict=None,
            kv_cache_manager=SimpleNamespace(block_pool=pool, free=free,
                get_blocks=lambda request_id: SimpleNamespace(blocks=[blocks]),
                pop_blocks_for_free=lambda actual: blocks),
            connector=SimpleNamespace(engine_id="p-engine",
                update_connector_output=lambda output: None))
        namespace = dict(FrontierTrace=module.FrontierTrace, Request=object,
                         KVConnectorOutput=object, Any=Any, logger=module.logger)
        exec(compile(ast.Module(bodies, []), str(path), "exec"), namespace)
        for name in names:
            setattr(scheduler, name, namespace[name].__get__(scheduler))
        return scheduler, request, blocks, calls, metadata

    def test_deferred_release_follows_actual_list_and_completed_fence(self):
        faults = (None, "off", "enqueue_record", "enqueue_read", "enqueue_capacity",
                  "return_record", "return_read", "return_capacity", "native")
        for fault in faults:
            with self.subTest(fault=fault):
                trace = module.FrontierTrace(self.inputs, 0)
                trace.capacity = 100000
                error = RuntimeError("native free") if fault == "native" else None
                scheduler, request, blocks, calls, _ = self.release_scheduler(
                    None if fault == "off" else trace, native_error=error)
                scheduler.processed_step_seq = 6
                pool = scheduler.kv_cache_manager.block_pool
                def observe(phase, operation):
                    trace.capacity = (1 if fault == phase + "_capacity" else 100000)
                    if fault == phase + "_read":
                        del pool.num_gpu_blocks
                    with patch.object(trace, "record", side_effect=(
                            RuntimeError("observer") if fault == phase + "_record"
                            else None), wraps=trace.record):
                        operation()
                    pool.num_gpu_blocks = 5
                observe("enqueue", lambda: scheduler._free_blocks(request))
                self.assertNotIn("p", scheduler.requests)
                self.assertEqual(len(scheduler.deferred_frees), 1)
                self.assertEqual(scheduler.deferred_frees[0][0], 7)
                self.assertIs(scheduler.deferred_frees[0][1], blocks)
                retained = fault not in ("off", "enqueue_record", "enqueue_read",
                                         "enqueue_capacity")
                self.assertEqual(len(trace.deferred_free_sources), int(retained))
                if retained:
                    self.assertIs(trace.deferred_free_sources[id(blocks)][0], blocks)
                sequence = trace.sequence
                scheduler._drain_deferred_frees()
                self.assertEqual((calls, trace.sequence), ([], sequence))
                scheduler.processed_step_seq = 7
                if error is not None:
                    with self.assertRaises(RuntimeError) as raised:
                        scheduler._drain_deferred_frees()
                    self.assertIs(raised.exception, error)
                else:
                    observe("return", scheduler._drain_deferred_frees)
                self.assertEqual(calls, [list(reversed(blocks))])
                self.assertEqual(len(scheduler.deferred_frees), 0)
                self.assertEqual(len(trace.deferred_free_sources), int(bool(error)))
                rows = list(map(json.loads, trace.records.splitlines()))
                returned = [r for r in rows if r["phase"] == "returned"]
                if fault in (None, "enqueue_record", "enqueue_read", "enqueue_capacity"):
                    self.assertEqual(len(returned), 1)
                    row = returned[0]
                    self.assertEqual(row["request_id"], "p" if retained else None)
                    self.assertEqual(row["enqueue_sequence"],
                                     rows[0]["sequence"] if retained else None)
                    self.assertEqual((row["block_list_id"], row["block_ids"],
                                      row["block_ref_counts"], row["free_blocks"]),
                                     (id(blocks), [2, 3], [0, 0], 4))
                else:
                    self.assertEqual(returned, [])
                trace.close(error)
                footer = json.loads(trace.path.read_text().splitlines()[-1])
                self.assertEqual(footer["pending_deferred_frees"], int(bool(error)))
                if fault not in (None, "off"):
                    self.assertFalse(footer["engine_trace_complete"])

    def test_unattributed_cow_list_cannot_consume_request_enqueue_identity(self):
        trace = module.FrontierTrace(self.inputs, 0)
        scheduler, request, blocks, calls, _ = self.release_scheduler(trace)
        scheduler.processed_step_seq = 6
        scheduler._free_blocks(request)
        other = [SimpleNamespace(block_id=b.block_id, ref_cnt=1) for b in blocks]
        scheduler.deferred_frees.appendleft((7, other))
        scheduler.processed_step_seq = 7
        scheduler._drain_deferred_frees()
        rows = list(map(json.loads, trace.records.splitlines()))
        self.assertEqual([r["request_id"] for r in rows], ["p", None, "p"])
        self.assertIsNone(rows[1]["enqueue_sequence"])
        self.assertEqual(rows[2]["enqueue_sequence"], rows[0]["sequence"])
        self.assertNotEqual(rows[1]["block_list_id"], rows[2]["block_list_id"])
        self.assertEqual(calls, [list(reversed(other)), list(reversed(blocks))])

    def test_native_p_notifications_and_expiry_keep_distinct_completion_causes(self):
        import ast
        from collections import defaultdict
        from queue import SimpleQueue
        root = source.parents[1] / "distributed/kv_transfer/kv_connector/v1/nixl"
        names = (("pull_worker.py", "_get_new_notifs"),
                 ("base_worker.py", "get_finished"))
        faults = (None, "off", "record", "read", "capacity", "native")
        for cause, fault in product(("consumers", "expiry"), faults):
            with self.subTest(cause=cause, fault=fault):
                trace = self.worker_trace()
                trace.capacity = 1 if fault == "capacity" else 100000
                notifications = [[b"HB:p", b"unknown:4", b"p:4"],
                                 [b"p:4"] if cause == "consumers" else []]
                calls, heartbeats, expired = [], [], []
                native_error = RuntimeError("native notifications")
                def get_notifs():
                    calls.append("notifications")
                    if fault == "native":
                        raise native_error
                    return {"native-peer": notifications.pop(0)}
                worker = SimpleNamespace(frontier_trace=None if fault == "off" else
                    trace, engine_id="p-engine", tp_rank=1, world_size=2,
                    transfer_topo=SimpleNamespace(tp_ratio=lambda n: -n // 2),
                    nixl_wrapper=SimpleNamespace(get_new_notifs=get_notifs),
                    _handle_heartbeat=heartbeats.append, _reqs_to_process={"p"},
                    _reqs_to_send={"p": 20.0}, _recving_transfers={},
                    consumer_notification_counts_by_req=defaultdict(int),
                    _failed_recv_reqs=SimpleQueue(),
                    _pop_done_transfers=lambda transfers: set(),
                    _sync_device_after_mamba_recv=lambda *args: None,
                    xfer_stats=SimpleNamespace(record_kv_expired_req=lambda:
                                               expired.append("p")))
                if fault == "read":
                    del worker.tp_rank
                namespace = dict(FrontierTrace=module.FrontierTrace, ReqId=str,
                    defaultdict=defaultdict, logger=module.logger,
                    time=SimpleNamespace(perf_counter=lambda: 21.0))
                for filename, name in names:
                    path = root / filename
                    node = next(n for n in ast.walk(ast.parse(path.read_text()))
                                if isinstance(n, ast.FunctionDef) and n.name == name)
                    exec(compile(ast.Module([node], []), str(path), "exec"), namespace)
                    setattr(worker, name, namespace[name].__get__(worker))
                with patch.object(trace, "record", side_effect=(
                        RuntimeError("observer") if fault == "record" else None),
                        wraps=trace.record):
                    if fault == "native":
                        with self.assertRaises(RuntimeError) as raised:
                            worker._get_new_notifs()
                        self.assertIs(raised.exception, native_error)
                    else:
                        self.assertEqual(worker._get_new_notifs(), set())
                        self.assertEqual(worker.consumer_notification_counts_by_req,
                                         {"p": 1})
                        self.assertEqual(worker._reqs_to_process, {"p"})
                        # The real method logs tp_rank before observer access.
                        worker.tp_rank = 1
                        self.assertEqual(worker.get_finished(), ({"p"}, set()))
                        self.assertEqual(worker._reqs_to_process, set())
                        self.assertEqual(worker._reqs_to_send, {})
                        self.assertEqual(worker.consumer_notification_counts_by_req, {})
                self.assertEqual(len(calls), 1 if fault == "native" else 2)
                self.assertEqual(heartbeats, [] if fault == "native" else ["p"])
                self.assertEqual(expired, ["p"] if cause == "expiry" and
                                 fault != "native" else [])
                rows = list(map(json.loads, trace.records.splitlines()))
                if fault is None:
                    self.assertEqual([r["phase"] for r in rows],
                        ["consumer_notification", "consumer_notification",
                         "consumers_finished"] if cause == "consumers" else
                        ["consumer_notification", "lease_expired"])
                    self.assertEqual(rows[0]["notification_count"], 1)
                    self.assertEqual(rows[0]["consumers_per_producer"], 2)
                    self.assertTrue(all(r["parent_id"] is None for r in rows))
                    if cause == "expiry":
                        self.assertEqual((rows[-1]["lease_deadline"],
                                          rows[-1]["observed_now"]), (20.0, 21.0))
                if fault in ("off", "record", "capacity", "native"):
                    self.assertEqual(rows, [])
                if fault == "read":
                    self.assertEqual(trace.error, "AttributeError")

    def test_frontend_initialization_and_native_shutdown_never_claim_engine_owner(self):
        import ast
        path = source.parent / "engine/core_client.py"
        tree = ast.parse(path.read_text())
        binding = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                       and ast.unparse(n.value) ==
                       "FrontierTrace.from_env(None, frontend=self)")
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "MPClient")
        shutdown = next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                        and n.name == "shutdown")
        faults = (None, "clean", "read", "record", "flush", "native")
        for fault in faults:
            with self.subTest(fault=fault):
                calls = []
                native_error = RuntimeError("native shutdown")
                def stop(*, timeout):
                    calls.append(("stop", timeout))
                    if fault == "native":
                        raise native_error
                class Resources:
                    engine_manager = SimpleNamespace(shutdown=stop)
                    def __call__(self):
                        calls.append("resources")
                frontend = SimpleNamespace(core_engines=[b"\x02\x00", b"\x03\x00"],
                    engine_ranks_managed=[2, 3], client_index=5, client_count=8,
                    resources=Resources(), _finalizer=SimpleNamespace(
                        detach=lambda: object()))
                if fault in ("read", "clean"):
                    del frontend.core_engines
                inputs = dict(self.inputs, mode="clean" if fault == "clean" else "light")
                namespace = dict(self=frontend, FrontierTrace=module.FrontierTrace,
                    logger=SimpleNamespace(info=lambda *a: None, info_once=lambda *a: None))
                with patch.dict(module.os.environ,
                                {"VLLM_FRONTIER_OBSERVER": json.dumps(inputs)},
                                clear=True), self.assertLogs(module.logger, "INFO") as logs:
                    exec(compile(ast.Module([binding], []), str(path), "exec"), namespace)
                    module.logger.info("test initialization completed")
                trace = frontend.frontier_trace
                if fault in ("clean", "read"):
                    self.assertIsNone(trace)
                else:
                    self.assertIsNone(trace.manifest["engine_request_owner"])
                    self.assertEqual(trace.manifest["coverage"],
                                     "frontend_host_transport_only")
                    self.assertEqual(trace.manifest["managed_engine_ids"], ["0200", "0300"])
                    self.assertEqual(trace.manifest["managed_engine_ranks"], [2, 3])
                    self.assertIn("coverage=frontend_host_transport_only", logs.output[0])
                    if fault == "record":
                        with patch.object(module.json, "dumps", side_effect=ValueError):
                            trace.record("frontend")
                    if fault == "flush":
                        trace.path.write_text("existing evidence")
                exec(compile(ast.Module([shutdown], []), str(path), "exec"), namespace)
                if fault == "native":
                    with self.assertRaises(RuntimeError) as raised:
                        namespace["shutdown"](frontend, timeout=3.0)
                    self.assertIs(raised.exception, native_error)
                else:
                    self.assertIsNone(namespace["shutdown"](frontend, timeout=3.0))
                self.assertEqual(calls, [("stop", 3.0)] +
                                 ([] if fault == "native" else ["resources"]))
                if trace is not None and fault != "flush":
                    footer = json.loads(trace.path.read_text().splitlines()[-1])
                    self.assertNotIn("engine_trace_complete", footer)
                    self.assertFalse(footer["run_verified"])
                    self.assertEqual(footer["frontend_trace_incomplete"],
                                     fault in ("native", "record"))

    def test_native_frontend_route_and_terminal_ownership_preserve_choices(self):
        import ast
        import asyncio
        import sys
        from collections import Counter
        path = source.parent / "engine/core_client.py"
        owner = next(n for n in ast.parse(path.read_text()).body
                     if isinstance(n, ast.ClassDef) and n.name == "DPLBAsyncMPClient")
        methods = [n for n in owner.body if isinstance(n, (ast.FunctionDef,
                   ast.AsyncFunctionDef)) and n.name in
                   ("get_core_engine_for_request", "process_engine_outputs")]
        cases = ("burst", "pressure", "explicit", "late", "native")
        for case, fault in product(cases, (None, "off", "record", "read", "capacity")):
            with self.subTest(case=case, fault=fault):
                trace = module.FrontierTrace(self.inputs, None)
                trace.capacity = 1 if fault == "capacity" else 100000
                engines = [b"\x02\x00", b"\x03\x00"]
                client = SimpleNamespace(frontier_trace=None if fault == "off" else
                    trace, core_engines=engines, engine_ranks_managed=[2, 3],
                    lb_engines=[[2, 0, 1.0], [0, 3, 0.0]] if case == "pressure"
                        else [[0, 0, 0.0], [0, 0, 0.0]],
                    engine_inflight=Counter(), reqs_in_flight={}, eng_start_index=0,
                    client_index=5, client_count=8, current_wave=7, engines_running=True)
                if fault == "read":
                    del client.current_wave
                calls, native_error = [], RuntimeError("native late routing")
                def late(params, count):
                    calls.append((params, count))
                    if case == "native":
                        raise native_error
                    return 1 if case == "late" else None
                namespace = dict(FrontierTrace=module.FrontierTrace, sys=sys,
                    EngineCoreRequest=object, EngineIdentity=bytes, EngineCoreOutputs=object,
                    get_late_interaction_engine_index=late)
                exec(compile(ast.Module(methods, []), str(path), "exec"), namespace)
                route, release = (namespace[name] for name in
                                  ("get_core_engine_for_request", "process_engine_outputs"))
                with patch.object(trace, "record", side_effect=(
                        RuntimeError("observer") if fault == "record" else None),
                        wraps=trace.record):
                    for index in range(2):
                        request = SimpleNamespace(request_id=str(index),
                            data_parallel_rank=1 if case == "explicit" else None,
                            pooling_params=None)
                        if case == "native":
                            with self.assertRaises(RuntimeError) as raised:
                                route(client, request)
                            self.assertIs(raised.exception, native_error)
                        else:
                            selected = route(client, request)
                            expected = (1 if case in ("explicit", "late") else
                                        1 - index if case == "pressure" else index)
                            self.assertIs(selected, engines[expected])
                            self.assertIs(client.reqs_in_flight[str(index)], selected)
                    before_release = dict(client.engine_inflight)
                    finished = SimpleNamespace(finished_requests=["0", "unknown", "0"],
                                               engine_index=3)
                    asyncio.run(release(client, finished))
                    self.assertNotIn("0", client.reqs_in_flight)
                    self.assertEqual(sum(client.engine_inflight.values()),
                                     0 if case == "native" else 1)
                self.assertEqual(len(calls), 0 if case == "explicit" else 2)
                rows = list(map(json.loads, trace.records.splitlines()))
                if fault is None:
                    self.assertEqual([r["phase"] for r in rows],
                        ["route_begin"] * 2 if case == "native" else
                        ["route_begin", "route_choice"] * 2 + ["terminal_release"])
                    self.assertTrue(all(r["parent_id"] is None for r in rows))
                    self.assertEqual(rows[0]["inflight_counts"], [0, 0])
                    self.assertEqual(rows[0]["engine_ids"], ["0200", "0300"])
                    if case != "native":
                        self.assertEqual(rows[-2]["inflight_counts"],
                                         [before_release.get(e, 0) for e in engines])
                        self.assertEqual(rows[-1]["output_engine_index"], 3)
                        self.assertEqual(rows[-1]["request_id"], "0")
                else:
                    self.assertEqual(rows, [])

    def test_frontend_observes_only_latest_accepted_stats_without_draining_again(self):
        import ast
        import asyncio
        from collections import Counter, deque
        path = source.parent / "engine/core_client.py"
        tree = ast.parse(path.read_text())
        start = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                     and ast.unparse(n) == "buf = None")
        body = next(n.body for n in ast.walk(tree)
                    if isinstance(getattr(n, "body", None), list) and start in n.body)
        loop = ast.parse("for iteration in [0]:\n    pass").body[0]
        loop.body = body[body.index(start):]
        function = ast.parse("def accept_stats():\n    pass").body[0]
        function.body = [loop]
        faults = (None, "off", "record", "read", "capacity", "native")
        for case, fault in product(("counts", "wave", "empty"), faults):
            with self.subTest(case=case, fault=fault):
                trace = module.FrontierTrace(self.inputs, None)
                trace.capacity = 1 if fault == "capacity" else 100000
                old_counts = [[8, 0, 0.0], [0, 1, 0.2]]
                client = SimpleNamespace(frontier_trace=None if fault == "off" else
                    trace, core_engines=[b"\x02\x00", b"\x03\x00"],
                    engine_ranks_managed=[2, 3], lb_engines=old_counts,
                    engine_inflight=Counter(), client_index=5, client_count=8,
                    eng_start_index=0, current_wave=7, engines_running=True)
                if fault == "read":
                    del client.engine_inflight
                counts = [[99, 0, 0.0], [99, 0, 0.0], [0, 4, 0.5], [3, 1, 0.9]]
                latest = (counts if case == "counts" else None, 9, False)
                pending = deque([] if case == "empty" else [(counts, 8, True), latest])
                polls, decoded = [], []
                class Again(Exception):
                    pass
                def recv(*, flags):
                    polls.append(flags)
                    if not pending:
                        return SimpleNamespace(exception=lambda: Again())
                    value = pending.popleft()
                    return SimpleNamespace(exception=lambda: None, result=lambda: value)
                native_error = RuntimeError("native decode")
                def decode(value):
                    decoded.append(value)
                    if fault == "native":
                        raise native_error
                    return value
                namespace = dict(self=client, socket=SimpleNamespace(recv=recv),
                    zmq=SimpleNamespace(Again=Again, NOBLOCK=object()), asyncio=asyncio,
                    msgspec=SimpleNamespace(msgpack=SimpleNamespace(decode=decode)),
                    FrontierTrace=module.FrontierTrace, logger=module.logger)
                exec(compile(ast.fix_missing_locations(ast.Module([function], [])),
                             str(path), "exec"), namespace)
                with patch.object(trace, "record", side_effect=(
                        RuntimeError("observer") if fault == "record" else None),
                        wraps=trace.record):
                    if fault == "native" and case != "empty":
                        with self.assertRaises(RuntimeError) as raised:
                            namespace["accept_stats"]()
                        self.assertIs(raised.exception, native_error)
                    else:
                        namespace["accept_stats"]()
                self.assertEqual(len(polls), 1 if case == "empty" else 3)
                self.assertEqual(decoded, [] if case == "empty" else [latest])
                accepted = case != "empty" and fault != "native"
                self.assertEqual(client.current_wave, 9 if accepted else 7)
                self.assertEqual(client.engines_running, not accepted)
                if accepted and case == "counts":
                    self.assertEqual(client.lb_engines, counts[2:4])
                    self.assertIs(client.lb_engines[0], counts[2])
                else:
                    self.assertIs(client.lb_engines, old_counts)
                rows = list(map(json.loads, trace.records.splitlines()))
                if fault is None and accepted:
                    self.assertEqual(len(rows), 1)
                    row = rows[0]
                    self.assertEqual((row["phase"], row["current_wave"],
                                      row["counts_present"], row["load_counts"]),
                                     ("stats_accepted", 9, case == "counts",
                                      client.lb_engines))
                else:
                    self.assertEqual(rows, [])

    def test_pending_deferred_list_prevents_complete_footer(self):
        trace = module.FrontierTrace(self.inputs, 0)
        scheduler, request, blocks, calls, _ = self.release_scheduler(trace)
        scheduler.processed_step_seq = 6
        scheduler._free_blocks(request)
        trace.close()
        footer = json.loads(trace.path.read_text().splitlines()[-1])
        self.assertEqual(footer["pending_deferred_frees"], 1)
        self.assertFalse(footer["engine_trace_complete"])
        self.assertEqual(calls, [])

    def test_held_and_immediate_release_observe_actual_pool_return(self):
        faults = (None, "off", "record", "read", "capacity", "native")
        for delayed, fault in product((False, True), faults):
            with self.subTest(delayed=delayed, fault=fault):
                trace = module.FrontierTrace(self.inputs, 0)
                trace.capacity = 1 if fault == "capacity" else 100000
                error = RuntimeError("native free") if fault == "native" else None
                scheduler, request, blocks, calls, metadata = self.release_scheduler(
                    None if fault == "off" else trace, delayed=delayed,
                    native_error=error)
                if fault == "read":
                    del scheduler.kv_cache_manager.block_pool.num_gpu_blocks
                recording = (patch.object(trace, "record", side_effect=
                             RuntimeError("observer")) if fault == "record" else
                             patch.object(trace, "record", wraps=trace.record))
                with recording:
                    def finish():
                        returned = scheduler._free_request(request)
                        self.assertIs(returned[0], metadata)
                        self.assertIsNone(returned[1])
                        if delayed:
                            self.assertEqual(calls, [])
                            self.assertIn("p", scheduler.requests)
                            scheduler._update_from_kv_xfer_finished(SimpleNamespace(
                                finished_recving=set(), finished_sending={"p"}))
                    if error is None:
                        finish()
                        self.assertNotIn("p", scheduler.requests)
                    else:
                        with self.assertRaises(RuntimeError) as raised:
                            finish()
                        self.assertIs(raised.exception, error)
                        self.assertIs(scheduler.requests["p"], request)
                self.assertEqual(scheduler.finished_req_ids, {"p"})
                self.assertEqual(calls, [list(reversed(blocks))])
                self.assertEqual([b.ref_cnt for b in blocks],
                                 [1, 1] if error else [0, 0])
                rows = list(map(json.loads, trace.records.splitlines()))
                if fault in (None, "native"):
                    expected = ["request_finished"]
                    if delayed:
                        expected.append("remote_send_notified")
                    expected += ["request_free_begin"]
                    if error is None:
                        expected += ["request_free_return"]
                    self.assertEqual([r["phase"] for r in rows], expected)
                    self.assertEqual(rows[0]["delay_free_blocks"], delayed)
                    begin = next(r for r in rows if r["phase"] == "request_free_begin")
                    self.assertEqual((begin["block_ids"], begin["block_ref_counts"]),
                                     ([[2, 3]], [[1, 1]]))
                    self.assertEqual(rows[-1]["free_blocks"], 2 if error else 4)
                    self.assertTrue(all(r["parent_id"] is None for r in rows))
                else:
                    self.assertEqual(rows, [])

    def test_engine_shares_its_existing_recorder_with_scheduler(self):
        import ast
        tree = ast.parse((source.parent / "engine/core.py").read_text())
        binding = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                       and any(isinstance(s, ast.Assign) and
                           ast.unparse(s.targets[0]) == "self.scheduler.frontier_trace"
                           for s in n.body))
        for recorder in (None, self.worker_trace()):
            scheduler = SimpleNamespace()
            engine = SimpleNamespace(frontier_trace=recorder, scheduler=scheduler)
            exec(compile(ast.Module([binding], []), "engine/core.py", "exec"),
                 {"self": engine})
            if recorder is None:
                self.assertFalse(hasattr(scheduler, "frontier_trace"))
            else:
                self.assertIs(scheduler.frontier_trace, recorder)

    def test_scheduler_receive_and_promotion_keep_native_state_and_failures(self):
        import ast
        from enum import Enum
        path = source.parent / "core/sched/scheduler.py"
        names = ("_update_waiting_for_remote_kv", "_try_promote_blocked_waiting_request",
                 "_update_from_kv_xfer_finished")
        bodies = [n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n, ast.FunctionDef) and n.name in names]
        status = Enum("Status", "WAITING_FOR_REMOTE_KVS WAITING PREEMPTED")
        cases = ((False, 8, 0), (False, 8, 1), (True, 4, 0), (True, 0, 0))
        faults = (None, "off", "record", "capacity", "native")
        for case, fault in product(cases, faults):
            failed, computed, preemptions = case
            with self.subTest(case=case, fault=fault):
                trace = module.FrontierTrace(self.inputs, 0)
                trace.capacity = 1 if fault == "capacity" else 100000
                request = SimpleNamespace(request_id="d", num_tokens=8,
                    num_computed_tokens=computed, num_preemptions=preemptions,
                    kv_transfer_params={}, status=status.WAITING_FOR_REMOTE_KVS)
                calls = []
                native_error = RuntimeError("native cache")
                def cache(*args):
                    calls.append(args)
                    if fault == "native":
                        raise native_error
                pool = SimpleNamespace(num_gpu_blocks=5,
                    free_block_queue=SimpleNamespace(num_free_blocks=3))
                scheduler = SimpleNamespace(frontier_trace=None if fault == "off"
                    else trace, requests={"d": request}, sched_step_seq=7,
                    processed_step_seq=6, needs_kv_cache_zeroing=False,
                    finished_recving_kv_req_ids=set(),
                    failed_recving_kv_req_ids={"d"} if failed else set(),
                    kv_cache_manager=SimpleNamespace(block_pool=pool,
                        cache_blocks=cache, free=cache),
                    connector=SimpleNamespace(engine_id="d-engine",
                        update_connector_output=lambda output: None))
                namespace = dict(FrontierTrace=module.FrontierTrace,
                    Request=object, RequestStatus=status, KVConnectorOutput=object,
                    logger=module.logger)
                exec(compile(ast.Module(bodies, []), str(path), "exec"), namespace)
                for name in names:
                    setattr(scheduler, name, namespace[name].__get__(scheduler))
                self.assertFalse(
                    scheduler._try_promote_blocked_waiting_request(request))
                self.assertEqual(calls, [])
                recording = (patch.object(trace, "record",
                             side_effect=RuntimeError("observer"))
                             if fault == "record" else
                             patch.object(trace, "record", wraps=trace.record))
                with recording:
                    scheduler._update_from_kv_xfer_finished(SimpleNamespace(
                        finished_recving={"d"}, finished_sending=set()))
                    self.assertEqual(scheduler.finished_recving_kv_req_ids, {"d"})
                    self.assertIs(request.status, status.WAITING_FOR_REMOTE_KVS)
                    if fault == "native":
                        with self.assertRaises(RuntimeError) as raised:
                            scheduler._try_promote_blocked_waiting_request(request)
                        self.assertIs(raised.exception, native_error)
                    else:
                        self.assertTrue(
                            scheduler._try_promote_blocked_waiting_request(request))
                        self.assertIs(request.status,
                            status.PREEMPTED if preemptions else status.WAITING)
                        self.assertEqual(request.num_computed_tokens,
                                         computed if failed else 7)
                        self.assertEqual(scheduler.finished_recving_kv_req_ids, set())
                        self.assertEqual(scheduler.failed_recving_kv_req_ids, set())
                self.assertEqual(len(calls), 1)
                self.assertIs(calls[0][0], request)
                self.assertEqual(len(calls[0]), 1 if failed and not computed else 2)
                rows = list(map(json.loads, trace.records.splitlines()))
                if fault in (None, "native"):
                    expected = ["remote_receive_notified"]
                    if fault is None:
                        expected += ["remote_receive_applied", "remote_promoted"]
                    self.assertEqual([r["phase"] for r in rows], expected)
                    self.assertEqual(rows[0]["failed"], failed)
                    self.assertTrue(all(r["parent_id"] is None for r in rows))
                    if fault is None:
                        self.assertEqual(rows[1]["failed"], failed)
                        self.assertEqual(rows[1]["request_status"],
                                         "WAITING_FOR_REMOTE_KVS")
                        self.assertEqual(rows[2]["request_status"], request.status.name)
                else:
                    self.assertEqual(rows, [])
                    if fault == "record":
                        self.assertEqual(trace.error, "RuntimeError")
                    if fault == "capacity":
                        self.assertGreater(trace.drops, 0)
