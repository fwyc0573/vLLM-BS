# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
MODEL_SOURCE = ROOT / "vllm/models/deepseek_v4/nvidia/model.py"
LOADER_UTILS_SOURCE = ROOT / "vllm/model_executor/model_loader/utils.py"


def _method_node(path: Path, class_name: str, method_name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )


def _function_node(path: Path, function_name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )


def _compile_function(node: ast.FunctionDef, namespace: dict):
    exec(compile(ast.Module([node], []), str(MODEL_SOURCE), "exec"), namespace)
    return namespace[node.name]


class _Tensor:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def view(self, _leading, groups, width):
        assert _leading == -1
        assert len(self.values) % (groups * width) == 0
        rows = []
        offset = 0
        for _ in range(len(self.values) // (groups * width)):
            group_rows = []
            for _ in range(groups):
                group_rows.append(self.values[offset : offset + width])
                offset += width
            rows.append(group_rows)
        return _Tensor(rows)

    def sum(self, dim):
        assert dim == 1
        return _Tensor(
            [
                [sum(group[column] for group in row) for column in range(len(row[0]))]
                for row in self.values
            ]
        )


class DeepseekV4DummyWeightsSourceTest(unittest.TestCase):
    def _model_types(self, *, is_first_rank: bool):
        class DeepseekV4DecoderLayer:
            pass

        namespace = {
            "DeepseekV4DecoderLayer": DeepseekV4DecoderLayer,
            "get_pp_group": lambda: SimpleNamespace(is_first_rank=is_first_rank),
        }

        class DeepseekV4Model:
            pass

        DeepseekV4Model.finalize_mhc_broadcast_weights = _compile_function(
            _method_node(
                MODEL_SOURCE,
                "DeepseekV4Model",
                "finalize_mhc_broadcast_weights",
            ),
            namespace,
        )

        class DeepseekV4ForCausalLM:
            pass

        DeepseekV4ForCausalLM.process_weights_after_loading = _compile_function(
            _method_node(
                MODEL_SOURCE,
                "DeepseekV4ForCausalLM",
                "process_weights_after_loading",
            ),
            namespace,
        )
        return DeepseekV4DecoderLayer, DeepseekV4Model, DeepseekV4ForCausalLM

    @staticmethod
    def _make_model(decoder_type, model_type, causal_type):
        layer = decoder_type()
        layer.hc_attn_fn = _Tensor([1, 2, 3, 4, 5, 6, 7, 8])
        layer.hc_attn_fn_broadcast = None
        layer.hc_mult = 2
        layer.hidden_size = 2

        inner = model_type()
        inner.layers = [layer]
        inner.start_layer = 0
        inner.end_layer = 1

        model = causal_type()
        model.model = inner
        return model, layer

    def test_generic_post_load_traversal_invokes_model_hook_once(self):
        class QuantizeMethodBase:
            pass

        class HpcModule:
            pass

        calls = []

        class Model:
            def named_modules(self):
                return [("", self)]

            def process_weights_after_loading(self):
                calls.append("model")

        namespace = {
            "nn": SimpleNamespace(Module=object),
            "torch": SimpleNamespace(device=object),
            "ModelConfig": object,
            "QuantizeMethodBase": QuantizeMethodBase,
            "HpcModule": HpcModule,
            "is_deferred_attention_layer": lambda _module: False,
            "device_loading_context": None,
            "release_device_memory_under_pressure": None,
            "set_torchao_reload_attrs": None,
        }
        process = _compile_function(
            _function_node(LOADER_UTILS_SOURCE, "process_weights_after_loading"),
            namespace,
        )

        process(
            Model(),
            SimpleNamespace(dtype="float32", quantization=None),
            SimpleNamespace(type="cpu"),
        )

        self.assertEqual(calls, ["model"])

    def test_dummy_post_load_initializes_exact_broadcast(self):
        decoder_type, model_type, causal_type = self._model_types(is_first_rank=True)
        model, layer = self._make_model(decoder_type, model_type, causal_type)

        model.process_weights_after_loading()

        self.assertEqual(layer.hc_attn_fn_broadcast.values, [[4, 6], [12, 14]])

    def test_checkpoint_finalization_is_not_repeated_by_post_load_hook(self):
        decoder_type, model_type, causal_type = self._model_types(is_first_rank=True)
        model, layer = self._make_model(decoder_type, model_type, causal_type)
        stale_broadcast = _Tensor([[11, 13]])
        layer.hc_attn_fn_broadcast = stale_broadcast

        model.model.finalize_mhc_broadcast_weights()
        checkpoint_broadcast = layer.hc_attn_fn_broadcast

        model.process_weights_after_loading()

        self.assertIsNot(checkpoint_broadcast, stale_broadcast)
        self.assertEqual(checkpoint_broadcast.values, [[4, 6], [12, 14]])
        self.assertIs(layer.hc_attn_fn_broadcast, checkpoint_broadcast)

    def test_non_first_pipeline_rank_remains_uninitialized(self):
        decoder_type, model_type, causal_type = self._model_types(is_first_rank=False)
        model, layer = self._make_model(decoder_type, model_type, causal_type)

        model.process_weights_after_loading()

        self.assertIsNone(layer.hc_attn_fn_broadcast)


if __name__ == "__main__":
    unittest.main()
