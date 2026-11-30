from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# requests

class StreamOptions(BaseModel):
    include_usage: bool = False      # if true, send one extra chunk with token counts before [DONE]


class CompletionRequest(BaseModel):
    # unknown fields (e.g. vLLM-specific extras) are ignored instead of rejected
    model_config = ConfigDict(extra="ignore")

    model: str
    prompt: str
    max_tokens: int = Field(16, ge=1)              # OpenAI's default
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    seed: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None

    # part of the OpenAI format but not supported yet
    n: int = 1
    best_of: int | None = None
    stop: str | list[str] | None = None
    logprobs: int | None = None
    echo: bool = False
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    def unsupported(self) -> str | None:
        # flags to caller if a feature is unsupported by the engine
        if self.n != 1 or (self.best_of not in (None, 1)):
            return "n / best_of > 1"
        if self.stop:
            return "stop"
        if self.logprobs is not None:
            return "logprobs"
        if self.echo:
            return "echo"
        if self.presence_penalty or self.frequency_penalty:
            return "presence_penalty / frequency_penalty"
        return None


# responses

FinishReason = Literal["stop", "length"]


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    logprobs: None = None
    finish_reason: FinishReason | None      # None on every streamed chunk except the last


class CompletionResponse(BaseModel):
    """A full response, and also the shape of each streamed chunk (with only the new text in `text`)."""
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int                            # unix timestamp
    model: str
    choices: list[CompletionChoice]
    usage: Usage | None = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "minivllm"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class ErrorDetail(BaseModel):
    message: str
    type: str                              
    param: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
