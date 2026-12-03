"""Weight-only int8: quantize/dequantize round trip, Int8Linear, and the quantized model vs the unquantized one."""
import pytest
import torch
import torch.nn.functional as F
from conftest import DEVICE, EOS
from helpers import paged_logits
from torch import nn

from minivllm import Engine, load_model
from minivllm.quant import Int8Linear, dequantize_per_row, quantize_per_row

LINEARS = {"self_attn": ["q_proj", "k_proj", "v_proj", "o_proj"], "mlp": ["gate_proj", "up_proj", "down_proj"]}

PROMPTS = ["The capital of France is", "def fibonacci(n):", "Q: What is 17 * 23?\nA:"]


# ---- quantize / dequantize ---------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_round_trip_within_half_a_step(dtype):
    torch.manual_seed(0)
    w = (torch.randn(256, 512) * 0.05).to(dtype)
    q, scale = quantize_per_row(w)

    assert q.dtype == torch.int8 and q.shape == w.shape
    assert scale.dtype == torch.float32 and scale.shape == (256,)
    assert q.abs().max() <= 127

    w_hat = dequantize_per_row(q, scale, dtype=torch.float32)
    err = (w_hat - w.float()).abs()
    # rounding moves each entry by at most half a quantization step of its row
    assert (err <= scale[:, None] / 2 + 1e-6).all()
    rel = err.norm() / w.float().norm()
    assert rel < 0.01, f"relative error {rel:.4f}"


def test_row_max_maps_to_127():
    w = torch.tensor([[0.5, -1.0, 0.25], [3.0, 1.5, -0.75]])
    q, scale = quantize_per_row(w)
    assert torch.equal(q.abs().amax(dim=1), torch.tensor([127, 127], dtype=torch.int8))
    assert torch.allclose(scale, torch.tensor([1.0, 3.0]) / 127)


def test_zero_row_has_no_nan():
    w = torch.randn(4, 16)
    w[2] = 0
    q, scale = quantize_per_row(w)
    w_hat = dequantize_per_row(q, scale, dtype=torch.float32)
    assert torch.isfinite(w_hat).all()
    assert (q[2] == 0).all() and (w_hat[2] == 0).all()


# ---- Int8Linear ----------------------------------------------------------------

@pytest.mark.parametrize("bias", [True, False])
def test_int8_linear_matches_linear(bias):
    torch.manual_seed(0)
    lin = nn.Linear(896, 128, bias=bias).to(torch.bfloat16)
    qlin = Int8Linear.from_linear(lin)

    assert qlin.weight_q.dtype == torch.int8
    if bias:
        assert torch.equal(qlin.bias, lin.bias.data)  # bias is copied, never quantized
    else:
        assert qlin.bias is None

    x = torch.randn(4, 896, dtype=torch.bfloat16)
    ref, out = lin(x), qlin(x)
    assert out.dtype == x.dtype and out.shape == ref.shape
    rel = ((out - ref).float().norm() / ref.float().norm()).item()
    assert rel < 0.02, f"relative error {rel:.4f}"


def test_int8_linear_buffers_follow_the_module():
    qlin = Int8Linear.from_linear(nn.Linear(32, 16))
    assert set(qlin.state_dict()) == {"weight_q", "scale", "bias"}
    assert list(qlin.parameters()) == []  # nothing trainable left


# ---- whole model -----------------------------------------------------------------

@pytest.fixture(scope="module")
def qmodel(checkpoint):
    return load_model(checkpoint[0], use_custom_kernels=False, dtype=torch.float32, device=DEVICE, quantize=True)


def weight_bytes(m):
    return sum(t.numel() * t.element_size() for t in [*m.parameters(), *m.buffers()])


def test_only_decoder_linears_are_swapped(qmodel):
    for layer in qmodel.model.layers:
        for parent, names in LINEARS.items():
            for name in names:
                mod = getattr(getattr(layer, parent), name)
                assert isinstance(mod, Int8Linear), f"{parent}.{name} not quantized"
                assert mod.scale.dtype == torch.float32  # .to(dtype) must not have touched it
    assert not any(isinstance(m, nn.Linear) for m in qmodel.modules())
    assert qmodel.model.embed_tokens.weight.dtype == torch.float32  # embedding / tied lm_head untouched


def test_quantized_model_is_smaller(model, qmodel):
    linear_params = sum(getattr(getattr(layer, p), n).weight.numel()
                        for layer in model.model.layers for p, ns in LINEARS.items() for n in ns)
    saved = weight_bytes(model) - weight_bytes(qmodel)
    # fp32 -> int8 saves 3 bytes per linear weight (minus a small fp32 scale per row)
    assert saved > 0.95 * 3 * linear_params


@pytest.mark.parametrize("text", PROMPTS, ids=lambda t: t[:24])
def test_quantized_logits_close_to_unquantized(make_engine, cfg, tokenizer, qmodel, text):
    ids = tokenizer(text).input_ids
    expected = paged_logits(make_engine(), ids)
    ours = paged_logits(Engine(cfg, tokenizer, qmodel, 256, eos_id=EOS), ids)

    # Raw logit distance is a poor metric here (~11% on real Qwen even though every weight is within ~1%
    # and the predictions match). Compare what matters: the next-token distribution and the argmax.
    kl = F.kl_div(ours.log_softmax(-1), expected.log_softmax(-1), log_target=True, reduction="none").sum(-1)
    assert kl.mean() < 0.2, f"mean KL {kl.mean():.4f}"
    agree = (ours.argmax(-1) == expected.argmax(-1)).float().mean().item()
    assert agree >= 0.85, f"top-1 agreement {agree:.2f}"


# ---- Triton W8A16 kernel (GPU only) ---------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs CUDA")
@pytest.mark.parametrize("M", [1, 7, 32, 300])                       # decode batch sizes and a prefill
@pytest.mark.parametrize("N,K", [(896, 896), (128, 896), (4864, 896), (896, 4864)])
@pytest.mark.parametrize("bias", [True, False])
def test_w8a16_kernel_matches_reference(M, N, K, bias):
    from minivllm.kernels.int8_matmul import w8a16_linear

    torch.manual_seed(0)
    lin = nn.Linear(K, N, bias=bias).to("cuda", torch.bfloat16)
    qlin = Int8Linear.from_linear(lin)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

    expected = qlin(x)                                            # dequantize + F.linear
    ours = w8a16_linear(x, qlin.weight_q, qlin.scale, qlin.bias)

    assert ours.shape == expected.shape and ours.dtype == torch.bfloat16
    rel = ((ours - expected).float().norm() / expected.float().norm()).item()
    assert rel < 1e-2, f"relative error {rel:.2e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs CUDA")
def test_int8_linear_uses_kernel_when_enabled():
    torch.manual_seed(0)
    lin = nn.Linear(896, 4864, bias=True).to("cuda", torch.bfloat16)
    fallback = Int8Linear.from_linear(lin, use_custom_kernel=False)
    fused = Int8Linear.from_linear(lin, use_custom_kernel=True)
    assert fused.use_custom_kernel

    x = torch.randn(3, 5, 896, device="cuda", dtype=torch.bfloat16)  # (B, T, K) like the model passes
    expected, ours = fallback(x), fused(x)
    assert ours.shape == (3, 5, 4864)
    rel = ((ours - expected).float().norm() / expected.float().norm()).item()
    assert rel < 1e-2, f"relative error {rel:.2e}"
