# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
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
