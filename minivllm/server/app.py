'''python -m minivllm.server.app --model Qwen/Qwen2.5-0.5B'''
import argparse
import asyncio
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from ..engine import Engine, RequestTooLongError
from ..sequence import StreamEvent
from .protocol import (
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    ErrorDetail,
    ErrorResponse,
    ModelCard,
    ModelList,
    Usage,
)

#the engine thread is no longer running, so the request can't be served.
class EngineStoppedError(RuntimeError):
    pass

# router that routes the engines output to the corresponding requests so that users get the responses
# they asked for

class OutboxRouter:

    def __init__(self, engine: Engine):
        self.engine = engine
        self.pending: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self.lock = threading.Lock() # pending is used from two threads
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def register(self, seq_id: int) -> asyncio.Queue:
        # puts the seq_id into the pending requests dictionary, locked to prevent race
        q: asyncio.Queue = asyncio.Queue()
        with self.lock:
            self.pending[seq_id] = (asyncio.get_running_loop(), q)
        return q

    def unregister(self, seq_id: int):
        with self.lock:
            self.pending.pop(seq_id, None)

    def _send(self, seq_id: int, item):
        with self.lock:
            target = self.pending.get(seq_id)
        if target is None:  # client disconnected
            return
        loop, q = target
        try:
            loop.call_soon_threadsafe(q.put_nowait, item)
        except RuntimeError:                             
            pass

    def _fail_all(self, exc: Exception):
        with self.lock:
            seq_ids = list(self.pending)
        for seq_id in seq_ids:
            self._send(seq_id, exc)

    def _run(self):
        while True:
            item = self.engine.outbox.get() # this will wait until something comes
            if item is None:
                # engine thread has stopped                            
                self._fail_all(EngineStoppedError("engine stopped"))
                return
            if isinstance(item, Exception):
                # engine crashed              
                self._fail_all(item)
                continue
            # finished Sequence or StreamEvent
            self._send(item.seq_id, item)  




def error_response(status: int, message: str, type_: str, param: str | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(message=message, type=type_, param=param))
    return JSONResponse(status_code=status, content=body.model_dump())


def finish_reason(last_token: int, eos_id: int) -> str:
    return "stop" if last_token == eos_id else "length"


def sse(payload) -> str:
    """One server-sent event: 'data: <json>' followed by a blank line."""
    body = payload if isinstance(payload, str) else payload.model_dump_json()
    return f"data: {body}\n\n"

# create the fastapi app sends requests to the outbox router and engine
def create_app(engine: Engine, model_name: str) -> FastAPI:

    router = OutboxRouter(engine)
    started_at = int(time.time())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start()
        router.start()
        yield
        engine.stop()                                    # router exits once it reads the None sentinel

    app = FastAPI(title="mini-vllm-adikeshn", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        param = ".".join(str(p) for p in first["loc"] if p != "body")
        return error_response(400, f"{param}: {first['msg']}", "invalid_request_error", param)

    @app.get("/")
    def read_root():
        return {"message": "Mini-vLLM project built by Adikesh Nathan"}

    @app.get("/health")
    async def health():
        if engine.stop_flag.is_set():
            return error_response(503, "engine is not running", "server_error")
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models() -> ModelList:
        return ModelList(data=[ModelCard(id=model_name, created=started_at)])

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        if engine.stop_flag.is_set():
            return error_response(503, "engine is not running", "server_error")

        feature = req.unsupported()
        if feature:
            return error_response(400, f"'{feature}' is not supported by this server", "invalid_request_error")

        try:
            seq = engine.make_sequence(req.prompt, temperature=req.temperature, top_p=req.top_p,
                                       max_new_tokens=req.max_tokens, seed=req.seed, stream=req.stream)
        except RequestTooLongError as e:
            return error_response(400, f"request too long: {e}", "invalid_request_error", "max_tokens")

        # register first, then give to engine
        q = router.register(seq.seq_id)
        engine.inbox.put(seq)

        request_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)
            return StreamingResponse(
                stream_completion(q, seq.seq_id, seq.prompt_length, request_id, created, include_usage),
                media_type="text/event-stream",
            )

        try:
            item = await q.get()           
        finally:
            router.unregister(seq.seq_id)

        if isinstance(item, EngineStoppedError):
            return error_response(503, str(item), "server_error")
        if isinstance(item, Exception):
            return error_response(500, f"engine error: {item!r}", "server_error")

        generated = item.token_ids[item.prompt_length:]
        return CompletionResponse(
            id=request_id,
            created=created,
            model=model_name,
            choices=[CompletionChoice(
                text=engine.tokenizer.decode(generated, skip_special_tokens=True),
                finish_reason=finish_reason(generated[-1], engine.eos_id),
            )],
            usage=Usage(prompt_tokens=item.prompt_length, completion_tokens=len(generated),
                        total_tokens=item.prompt_length + len(generated)),
        )

    async def stream_completion(q: asyncio.Queue, seq_id: int, prompt_tokens: int,
                                request_id: str, created: int, include_usage: bool):
        tokens: list[int] = []
        sent = ""

        def chunk(text: str, reason: str | None) -> str:
            return sse(CompletionResponse(id=request_id, created=created, model=model_name,
                                          choices=[CompletionChoice(text=text, finish_reason=reason)]))

        try:
            while True:
                item = await q.get()
                if isinstance(item, Exception):
                    yield sse(ErrorResponse(error=ErrorDetail(message=f"engine error: {item!r}", type="server_error")))
                    break

                assert isinstance(item, StreamEvent)
                tokens.append(item.new_token)
                text = engine.tokenizer.decode(tokens, skip_special_tokens=True)

                if not item.finished:
                    if text.endswith("�"): # wait for the rest of this character, some tokens dont correspond to an exact char
                        continue
                    if text[len(sent):]:
                        yield chunk(text[len(sent):], None)
                        sent = text
                    continue

                # last token
                yield chunk(text[len(sent):], finish_reason(item.new_token, engine.eos_id))
                if include_usage:
                    yield sse(CompletionResponse(id=request_id, created=created, model=model_name, choices=[],
                                                 usage=Usage(prompt_tokens=prompt_tokens,
                                                             completion_tokens=len(tokens),
                                                             total_tokens=prompt_tokens + len(tokens))))
                break
            yield sse("[DONE]")
        finally:
            # key inefficiency. Right now the engine will still keep on generating even if the request has disconnected
            # implement an abort on the engine
            router.unregister(seq_id)

    return app


def main():
    import torch
    import uvicorn
    from transformers import AutoTokenizer

    from ..config import Config
    from ..loader import download, load_model

    parser = argparse.ArgumentParser(description="Serve a Qwen2 model with an OpenAI-compatible API")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Hugging Face repo id")
    parser.add_argument("--served-name", default=None, help="name clients pass as 'model' (default: repo name)")
    parser.add_argument("--num-blocks", type=int, default=2048, help="KV cache blocks of 16 tokens each")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    model_dir = download(args.model)
    cfg = Config.from_json(f"{model_dir}/config.json")
    model = load_model(model_dir, dtype=getattr(torch, args.dtype), device=args.device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # max_len must match RoPE table length
    engine = Engine(cfg, tokenizer, model, args.num_blocks, max_len=model.model.cos.shape[0])
    app = create_app(engine, args.served_name or args.model.split("/")[-1])
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
