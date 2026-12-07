import os

from vllm.v1.worker import gpu_worker
from ..model_runners.GPUModelRunner import NNsightGPUModelRunner
from vllm.v1.worker import gpu_model_runner


class NNsightGPUWorker(gpu_worker.Worker):
    """Custom vLLM GPU worker that uses :class:`NNsightGPUModelRunner`.

    Monkey-patches the default ``GPUModelRunner`` class before
    initialization so vLLM creates NNsight-aware model runners
    that can execute intervention code during model forward passes.
    """

    def __init__(self, *args, **kwargs):

        # vLLM 0.24+ defaults some architectures to a second "V2" model
        # runner (vllm/v1/worker/gpu/model_runner.py) that ignores the
        # patch below, so interventions would silently not run. Force the
        # V1 runner; VllmConfig.use_v2_model_runner reads this env var at
        # Worker.__init__ time. No-op on vLLM versions without a V2 runner.
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"

        gpu_model_runner.GPUModelRunner = NNsightGPUModelRunner

        super().__init__(*args, **kwargs)

    def init_device(self):
        # NNsightRayExecutor sets distributed_executor_backend to a class
        # instead of the string "ray". vLLM's init_device skips
        # local_world_size checks for "ray" backends, so normalize the
        # value before calling super().
        backend = self.parallel_config.distributed_executor_backend
        if backend is not None and not isinstance(backend, str):
            from vllm.v1.executor.ray_executor import RayDistributedExecutor

            if issubclass(backend, RayDistributedExecutor):
                self.parallel_config.distributed_executor_backend = "ray"
        super().init_device()

        if not isinstance(self.model_runner, NNsightGPUModelRunner):
            raise RuntimeError(
                f"vLLM instantiated {type(self.model_runner).__name__} instead of "
                "NNsightGPUModelRunner, so interventions would silently not run. "
                "This vLLM version selects the model runner through a code path "
                "NNsight does not patch (e.g. the V2 model runner)."
            )

    def collect_nnsight(self, req_ids: list[str], finished_req_ids: list[str] | None = None):
        return self.model_runner.collect_nnsight(req_ids, finished_req_ids)
