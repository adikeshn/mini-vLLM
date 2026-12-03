import glob

import huggingface_hub
import torch
from safetensors.torch import load_file

from .config import Config
from .model import Qwen2ForCausalLM
from .quant import quantize_model

def download(repo_id: str = "Qwen/Qwen2.5-0.5B") -> str:

    path = "./" + repo_id.split("/")[-1]

    huggingface_hub.snapshot_download(
      repo_id=repo_id,
      local_dir=path
    )
    return path

def load_model(model_dir: str, use_custom_kernels: bool = True, dtype: torch.dtype = torch.bfloat16,
               device: str = "cuda", quantize: bool = False) -> Qwen2ForCausalLM:
    cfg = Config.from_json(f"{model_dir}/config.json")
    model = Qwen2ForCausalLM(cfg, use_custom_kernel=use_custom_kernels)

    # read every .safetensors file into the model architecture
    state_dict = {}
    for path in glob.glob(f"{model_dir}/*.safetensors"):
        state_dict.update(load_file(path))

    state_dict.pop("lm_head.weight", None)   # tied to embed_tokens, so not a separate param


    model.load_state_dict(state_dict, strict=True)

    model.to(device=device, dtype=dtype).eval()

    if quantize:
        quantize_model(model, use_custom_kernel=use_custom_kernels) 

    return model

