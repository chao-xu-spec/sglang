"""The draft-private FP8 lm_head on gfx95: parity with the BF16 head, wide-batch fallback, refresh and isolation."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    should_apply_lm_head_quant_method,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_lm_head_fp8 import (
    FP8_DRAFT_LM_HEAD_MAX_ROWS,
    fp8_draft_lm_head_applies,
    make_fp8_draft_lm_head,
    refresh_fp8_draft_lm_head,
)
from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    refresh_draft_lm_head_from_target,
)
from sglang.srt.utils.aiter import use_aiter_gfx95
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and use_aiter_gfx95()),
    reason="gfx95 with SGLANG_USE_AITER required",
)

VOCAB, HIDDEN = 8192, 1024
_FP8_PARAMS = ("weight_fp8", "weight_scale_fp8")


def _head(seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(VOCAB, HIDDEN, device="cuda", generator=gen) * 0.02
    head = nn.Module()
    head.weight = nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
    return head


def _hidden(rows):
    return torch.randn(rows, HIDDEN, device="cuda").to(torch.bfloat16)


def _rel(out, ref):
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


class TestFp8DraftLmHead(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")
        torch.manual_seed(0)
        self.logits = LogitsProcessor(
            SimpleNamespace(vocab_size=VOCAB, hidden_size=HIDDEN)
        )

    def test_decode_widths_match_the_bf16_head(self):
        source = _head()
        head = make_fp8_draft_lm_head(source)
        self.assertTrue(should_apply_lm_head_quant_method(head, head.quant_method))
        for rows in (1, 4, 16, FP8_DRAFT_LM_HEAD_MAX_ROWS):
            x = _hidden(rows)
            ref = self.logits._compute_lm_head(x, source)
            out = self.logits._compute_lm_head(x, head)
            self.assertEqual(out.shape, (rows, VOCAB))
            self.assertLess(_rel(out, ref), 5e-2, msg=f"rows={rows}")
            self.assertTrue(torch.equal(out.argmax(-1), ref.argmax(-1)))

    def test_wide_batches_use_the_shared_bf16_head(self):
        source = _head()
        head = make_fp8_draft_lm_head(source)
        x = _hidden(FP8_DRAFT_LM_HEAD_MAX_ROWS + 1)
        self.assertTrue(
            torch.equal(
                self.logits._compute_lm_head(x, head),
                self.logits._compute_lm_head(x, source),
            )
        )

    def test_source_head_is_left_unchanged(self):
        source = _head()
        source.quant_config = object()
        before = source.weight.data.clone()
        head = make_fp8_draft_lm_head(source)
        self.assertIs(head.weight, source.weight)
        self.assertTrue(torch.equal(source.weight.data, before))
        self.assertIsNone(head.quant_config)
        self.assertNotIn("weight_fp8", dict(source.named_parameters()))
        for name in _FP8_PARAMS:
            self.assertTrue(getattr(head, name).derived_weight_copy)

    def test_refresh_follows_new_weights_in_place(self):
        """After an online weight update the draft must read the new head, from the
        same buffers its captured graphs point at."""
        head = make_fp8_draft_lm_head(_head(seed=0))
        ptrs = [getattr(head, name).data_ptr() for name in _FP8_PARAMS]
        updated = _head(seed=1)
        target = SimpleNamespace(get_embed_and_head=lambda: (None, updated.weight))
        refresh_draft_lm_head_from_target(
            head=head, target_model=target, hot_token_id=None
        )
        self.assertEqual(ptrs, [getattr(head, name).data_ptr() for name in _FP8_PARAMS])
        x = _hidden(4)
        ref = self.logits._compute_lm_head(x, updated)
        self.assertLess(_rel(head.quant_method.apply(head, x), ref), 5e-2)
        with self.assertRaises(ValueError):
            refresh_fp8_draft_lm_head(head, updated.weight[:64])

    def test_loader_hooks_leave_the_fp8_copy_alone(self):
        model = nn.Module()
        model.lm_head = make_fp8_draft_lm_head(_head())
        before = {n: getattr(model.lm_head, n).data.clone() for n in _FP8_PARAMS}
        device = torch.device("cuda")
        DefaultModelLoader.restore_weights_before_loading(model, device)
        DefaultModelLoader.postprocess_weights(model, device)
        for name in _FP8_PARAMS:
            self.assertTrue(
                torch.equal(getattr(model.lm_head, name).data, before[name])
            )

    def test_only_a_bf16_lm_head_gets_the_copy(self):
        with mock.patch(
            "sglang.srt.layers.vocab_parallel_embedding.ParallelLMHead", nn.Module
        ):
            self.assertTrue(fp8_draft_lm_head_applies(_head()))
            fp32 = nn.Module()
            fp32.weight = nn.Parameter(torch.zeros(8, 8, device="cuda"))
            self.assertFalse(fp8_draft_lm_head_applies(fp32))
        self.assertFalse(fp8_draft_lm_head_applies(_head()))  # not a ParallelLMHead


if __name__ == "__main__":
    sys.exit(unittest.main())
