import modal

MODEL = "Qwen/Qwen2.5-0.5B"
MODEL_DIR = "/models/" + MODEL.split("/")[-1]
NUM_BLOCKS = 2048        # 16-token blocks
GPU = "L4"               

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "safetensors", "huggingface_hub", "transformers", "fastapi[standard]")
    .add_local_python_source("minivllm")     # ships the local package into the container
)
weights = modal.Volume.from_name("minivllm-weights", create_if_missing=True)
app = modal.App("mini-vllm", image=image)


@app.cls(
    gpu=GPU,
    volumes={"/models": weights},
    scaledown_window=300,    # shut down after 5 idle minutes, so idle time costs nothing
    max_containers=1,        # one engine: every request batches together, and benchmarks stay clean
    timeout=600,
)
@modal.concurrent(max_inputs=100)   # without this Modal sends one request at a time and nothing ever batches
class Server:
    @modal.enter()
    def load(self):
        import os

        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        from minivllm import Config, Engine, load_model
        from minivllm.server.app import create_app

        # first cold start only: download the weights into the volume so later starts read from disk
        if not os.path.exists(f"{MODEL_DIR}/model.safetensors"):
            snapshot_download(repo_id=MODEL, local_dir=MODEL_DIR)
            weights.commit()

        cfg = Config.from_json(f"{MODEL_DIR}/config.json")
        model = load_model(MODEL_DIR, use_custom_kernels=True, dtype=torch.bfloat16, device="cuda")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        engine = Engine(cfg, tokenizer, model, NUM_BLOCKS, max_len=model.model.get_buffer("cos").shape[0])

        # create_app's lifespan starts the engine and router threads, and stops them when the container exits
        self.web_app = create_app(engine, MODEL.split("/")[-1])

    @modal.asgi_app()
    def serve(self):
        return self.web_app