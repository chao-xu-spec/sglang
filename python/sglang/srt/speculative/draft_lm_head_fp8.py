"""A draft-private FP8 copy of the lm_head for MTP drafts on gfx95 (AITER).

The draft reads the full lm_head once per draft step. The target keeps its own
BF16 head for verification, so only the acceptance length can change. Batches
wider than the decode sizes this copy wins at keep the shared BF16 head.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    DERIVED_WEIGHT_COPY,
    derived_weights_region,
)
from sglang.srt.utils.aiter import use_aiter_gfx95

if TYPE_CHECKING:
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

# Draft rows (requests x draft tokens) the FP8 GEMM beats the BF16 head at:
# 1.6x at 1-16 rows, 1.3-1.6x at 32-64, 0.7-0.8x at 80-128
# (vocab 248320, hidden 2560, MI355X).
FP8_DRAFT_LM_HEAD_MAX_ROWS = 64
_FP8_PARAMS = ("weight_fp8", "weight_scale_fp8")


def fp8_draft_lm_head_applies(head: nn.Module) -> bool:
    """A BF16 ParallelLMHead of a draft on gfx95 with AITER."""
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    return (
        use_aiter_gfx95()
        and isinstance(head, ParallelLMHead)
        and head.weight.dtype == torch.bfloat16
        and head.weight.dim() == 2
        and head.weight.is_cuda
    )


@torch.no_grad()
def quantize_fp8_rows(
    weight: torch.Tensor, *, chunk_rows: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] float weight -> (per-row FP8 [N, K] preshuffled for AITER's a8w8 GEMM, fp32 [N, 1] scales)."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight

    fp8_max = torch.finfo(dtypes.fp8).max
    scale = weight.abs().amax(-1, keepdim=True).float().clamp_(min=1e-12) / fp8_max
    q = torch.empty(weight.shape, dtype=dtypes.fp8, device=weight.device)
    for start in range(0, weight.shape[0], chunk_rows):
        end = start + chunk_rows
        q[start:end] = (
            (weight[start:end].float() / scale[start:end])
            .clamp_(-fp8_max, fp8_max)
            .to(dtypes.fp8)
        )
    return shuffle_weight(q, layout=(16, 16)), scale


class Fp8DraftLmHeadMethod(QuantizeMethodBase):
    """Runs the FP8 draft copy at decode widths and the shared BF16 head otherwise;
    the inherited load hooks are no-ops, since a reload must not re-quantize it."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            bias is None
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and 0 < x.shape[0] <= FP8_DRAFT_LM_HEAD_MAX_ROWS
        ):
            import aiter
            from aiter import dtypes

            x = x.contiguous()
            x_q = torch.empty(x.shape, dtype=dtypes.fp8, device=x.device)
            x_scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
            aiter.dynamic_per_token_scaled_quant(x_q, x, x_scale)
            return aiter.gemm_a8w8_bpreshuffle(
                x_q,
                layer.weight_fp8,
                x_scale,
                layer.weight_scale_fp8,
                dtype=torch.bfloat16,
            )
        logits = torch.matmul(x.to(layer.weight.dtype), layer.weight.T)
        if bias is not None:
            logits = logits + bias
        return logits


def make_fp8_draft_lm_head(
    source: nn.Module,
    *,
    memory_saver_adapter: Optional[TorchMemorySaverAdapter] = None,
) -> nn.Module:
    """A copy of `source` (a BF16 ParallelLMHead) whose decode-width GEMM runs FP8."""
    weight = source.weight.data
    head = copy.copy(source)
    # Fresh registries so the copy never writes into the (possibly shared) source;
    # the BF16 weight stays shared for the wide-batch fallback.
    head._parameters = {"weight": source.weight}
    head._buffers = dict(source._buffers)
    head._modules = {}
    head.quant_config = None
    with derived_weights_region(memory_saver_adapter):
        q, scale = quantize_fp8_rows(weight)
    for name, value in zip(_FP8_PARAMS, (q, scale)):
        param = nn.Parameter(value, requires_grad=False)
        setattr(param, DERIVED_WEIGHT_COPY, True)
        setattr(head, name, param)
    head.quant_method = Fp8DraftLmHeadMethod()
    logger.info(
        "Draft lm_head: FP8 copy for the draft at <= %s rows (%s rows, +%.2f GB).",
        FP8_DRAFT_LM_HEAD_MAX_ROWS,
        weight.shape[0],
        q.numel() * q.element_size() / 1e9,
    )
    return head


@torch.no_grad()
def refresh_fp8_draft_lm_head(head: nn.Module, weight: torch.Tensor) -> None:
    """Re-quantize `weight` into `head`'s FP8 buffers in place; captured graphs keep their pointers."""
    if tuple(weight.shape) != tuple(head.weight_fp8.shape):
        raise ValueError(
            f"Draft lm_head refresh got shape {tuple(weight.shape)}, expected "
            f"{tuple(head.weight_fp8.shape)}."
        )
    q, scale = quantize_fp8_rows(weight)
    head.weight_fp8.data.copy_(q)
    head.weight_scale_fp8.data.copy_(scale)
