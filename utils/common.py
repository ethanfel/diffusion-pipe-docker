from contextlib import contextmanager
import gc
import time
import math
from pathlib import Path
import os

import torch
import deepspeed.comm.comm as dist
import imageio
from safetensors import safe_open


DTYPE_MAP = {
    'float32': torch.float32,
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
    'float8': torch.float8_e4m3fn,
    'float8_e4m3fn': torch.float8_e4m3fn,
    'float8_e5m2': torch.float8_e5m2,
}
VIDEO_EXTENSIONS = set()
for x in imageio.config.video_extensions:
    VIDEO_EXTENSIONS.add(x.extension)
    VIDEO_EXTENSIONS.add(x.extension.upper())
AUTOCAST_DTYPE = None


def get_rank():
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def is_schedulefree_optimizer(optimizer):
    # Schedule-Free optimizers (e.g. ProdigyPlusScheduleFree) keep a separate averaged copy of the
    # weights. The live parameters hold the "train" weights during optimization; calling eval() lerps
    # them to the averaged weights and train() restores them. They expose train()/eval() and tag every
    # param group with a 'train_mode' flag. We detect them structurally rather than by class name so the
    # check also covers other schedule-free optimizers. Unwrap one level in case Deepspeed wrapped it.
    for candidate in (optimizer, getattr(optimizer, 'optimizer', None)):
        if (
            candidate is not None
            and callable(getattr(candidate, 'train', None))
            and callable(getattr(candidate, 'eval', None))
            and any('train_mode' in group for group in getattr(candidate, 'param_groups', []))
        ):
            return candidate
    return None


@contextmanager
def optimizer_eval_mode(optimizer):
    # Materialize the averaged ("eval") weights for the duration of the block, then restore the train
    # weights. Use this around anything that reads the model weights for inference or export: validation
    # loss and saving the exported model. Do NOT use it around save_checkpoint(): a resumable checkpoint
    # must store the train weights (plus the optimizer's averaging state) so training continues exactly.
    # No-op for optimizers that aren't schedule-free.
    sf_optimizer = is_schedulefree_optimizer(optimizer)
    if sf_optimizer is not None:
        sf_optimizer.eval()
    try:
        yield
    finally:
        if sf_optimizer is not None:
            sf_optimizer.train()


def resolve_model_path(path):
    # Resolve a model file location that may be a Hugging Face Hub reference, returning a local path.
    #   - A normal local path is returned unchanged.
    #   - 'hf://<org>/<name>/<file/path/in/repo>' is downloaded via hf_hub_download and the local
    #     cached path is returned. An optional '@<revision>' after the repo name pins a branch/tag/
    #     commit, e.g. 'hf://Comfy-Org/Krea-2@main/vae/qwen_image_vae.safetensors'.
    # Downloads are cached in the standard HF hub cache (HF_HOME / HF_HUB_CACHE), so a file is only
    # fetched once and is shared across runs.
    if not isinstance(path, str) or not path.startswith('hf://'):
        return path
    from huggingface_hub import hf_hub_download
    ref = path[len('hf://'):]
    parts = ref.split('/')
    if len(parts) < 3:
        raise ValueError(f"Invalid hf:// model reference '{path}'. Expected 'hf://<org>/<name>/<file-path>'.")
    repo_id = '/'.join(parts[:2])
    filename = '/'.join(parts[2:])
    revision = None
    if '@' in repo_id:
        repo_id, revision = repo_id.split('@', 1)
    try:
        is_main = is_main_process()
    except Exception:
        is_main = True
    if is_main:
        print(f'Resolving model file from the Hugging Face Hub: {repo_id}/{filename}' + (f'@{revision}' if revision else ''))
    return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)


@contextmanager
def zero_first():
    if not is_main_process():
        dist.barrier()
    yield
    if is_main_process():
        dist.barrier()


@contextmanager
def one_at_a_time():
    for i in range(int(os.environ['LOCAL_SIZE'])):
        if i == int(os.environ['LOCAL_RANK']):
            yield
        dist.barrier()


def empty_cuda_cache():
    gc.collect()
    torch.cuda.empty_cache()


@contextmanager
def log_duration(name):
    start = time.time()
    try:
        yield
    finally:
        print(f'{name}: {time.time()-start:.3f}')


def load_safetensors(path):
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def load_state_dict(path):
    path = str(path)
    if path.endswith('.safetensors'):
        sd = load_safetensors(path)
    else:
        sd = torch.load(path, weights_only=True)
    for key in sd:
        if key.endswith('scale_input') or key.endswith('scale_weight'):
            raise ValueError('fp8_scaled weights are not supported. Please use bf16 or normal fp8 weights.')
    return sd


def iterate_safetensors(path):
    path = Path(path)
    if path.is_dir():
        safetensors_files = list(path.glob('*.safetensors'))
        if len(safetensors_files) == 0:
            raise FileNotFoundError(f'Cound not find safetensors files in directory {path}')
    else:
        if path.suffix != '.safetensors':
            raise ValueError(f'Expected {path} to be a safetensors file')
        safetensors_files = [path]
    for filename in safetensors_files:
        with safe_open(str(filename), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith('scale_input') or key.endswith('scale_weight'):
                    raise ValueError('fp8_scaled weights are not supported. Please use bf16 or normal fp8 weights.')
                yield key, f.get_tensor(key)


def round_to_nearest_multiple(x, multiple):
    return int(round(x / multiple) * multiple)


def round_down_to_multiple(x, multiple):
    return int((x // multiple) * multiple)


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_t_distribution(model_config):
    timestep_sample_method = model_config.get('timestep_sample_method', 'logit_normal')

    if timestep_sample_method == 'logit_normal':
        dist = torch.distributions.normal.Normal(0, 1)
    elif timestep_sample_method == 'uniform':
        dist = torch.distributions.uniform.Uniform(0, 1)
    else:
        raise NotImplementedError()

    n_buckets = 10_000
    delta = 1 / n_buckets
    min_quantile = delta
    max_quantile = 1 - delta
    quantiles = torch.linspace(min_quantile, max_quantile, n_buckets)
    t = dist.icdf(quantiles)

    if timestep_sample_method == 'logit_normal':
        sigmoid_scale = model_config.get('sigmoid_scale', 1.0)
        t = t * sigmoid_scale
        t = torch.sigmoid(t)

    return t


def slice_t_distribution(t, min_t=0.0, max_t=1.0):
    start = torch.searchsorted(t, min_t).item()
    end = torch.searchsorted(t, max_t).item()
    return t[start:end]


def sample_t(t, batch_size, quantile=None):
    if quantile is not None:
        i = (torch.full((batch_size,), quantile) * len(t)).to(torch.int32)
    else:
        i = torch.randint(0, len(t), size=(batch_size,))
    return t[i]
