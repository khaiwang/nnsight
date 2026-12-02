"""The meta tree of a quantized checkpoint: vLLM's loader post-processes quantized weights by
reading their values, which a meta tensor does not have. CPU only."""
from types import SimpleNamespace

import pytest
import torch

from nnsight.modeling.vllm import VLLM


class _ReadsScales:
    """Stands in for FP8 requantization, which reads a scale with `.item()` after loading."""

    def __init__(self):
        from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

        class Method(QuantizeMethodBase):
            requires_device_loading = False
            supports_pre_processed_weights = True

            def create_weights(self, *args, **kwargs):
                pass

            def apply(self, *args, **kwargs):
                pass

            def process_weights_after_loading(self, layer):
                if layer.weight_scale.max().item() > 0:      # raises on meta
                    layer.weight_scale = torch.nn.Parameter(layer.weight_scale * 2)

        self.method = Method()


def _load(quantized):
    """vLLM's own `BaseModelLoader.load_model` on a two-layer meta tree, inside `_meta_weights`."""
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    class Loader(BaseModelLoader):
        def download_model(self, model_config):
            pass

        def load_weights(self, model, model_config):
            pass

        def create_model(self, vllm_config, model_config, prefix=""):
            model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
            method = _ReadsScales().method
            for layer in model:
                layer.quant_method = method
                layer.weight_scale = torch.nn.Parameter(torch.ones(4))
            return model

    config = SimpleNamespace(
        device_config=SimpleNamespace(device="meta"), load_config=SimpleNamespace(device="meta"),
        quant_config=None, model_config=None)
    model_config = SimpleNamespace(dtype=torch.float32, quantization="fp8" if quantized else None,
                                   word_embeddings_untied_by_checkpoint=False)
    with VLLM._meta_weights(quantized):
        return Loader(SimpleNamespace(device="meta")).load_model(config, model_config)


def test_a_quantized_meta_tree_loads_without_post_processing_its_weights():
    model = _load(quantized=True)
    assert [name for name, _ in model.named_modules()] == ["", "0", "1"]
    assert all(layer.weight.is_meta and layer.weight_scale.is_meta for layer in model)


def test_an_unquantized_meta_tree_still_runs_the_post_processing():
    with pytest.raises(RuntimeError, match="meta"):
        _load(quantized=False)
