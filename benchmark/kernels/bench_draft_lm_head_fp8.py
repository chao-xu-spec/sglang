"""Time the draft lm_head projection: the shared BF16 head vs the draft's FP8 copy.

Run on gfx95 with SGLANG_USE_AITER=1:
    python benchmark/kernels/bench_draft_lm_head_fp8.py --vocab 248320 --hidden 2560
Each timing is a graph of ``--calls`` projections replayed after a 256 MiB cache flush.
"""

import argparse
import statistics
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_lm_head_fp8 import make_fp8_draft_lm_head
from sglang.test.parallel_groups import publish


def _time_graph(fn, *, calls, flush, reps=8):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    times = []
    for _ in range(reps):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000 / calls)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--hidden", type=int, default=2560)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 48, 64, 96]
    )
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="bench")
    logits = LogitsProcessor(
        SimpleNamespace(vocab_size=args.vocab, hidden_size=args.hidden)
    )
    source = nn.Module()
    source.weight = nn.Parameter(
        (torch.randn(args.vocab, args.hidden, device="cuda") * 0.02).to(torch.bfloat16),
        requires_grad=False,
    )
    head = make_fp8_draft_lm_head(source)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")

    print("| rows | BF16 head (us) | draft FP8 head (us) | speedup | rel L2 |")
    print("|---|---|---|---|---|")
    for rows in args.rows:
        x = torch.randn(rows, args.hidden, device="cuda").to(torch.bfloat16)
        ref = logits._compute_lm_head(x, source).float()
        got = logits._compute_lm_head(x, head).float()
        rel = ((got - ref).norm() / ref.norm()).item()
        times = {}
        for name, h in (("bf16", source), ("fp8", head)):
            times[name] = [
                _time_graph(
                    lambda: logits._compute_lm_head(x, h), calls=args.calls, flush=flush
                )
                for _ in range(args.runs)
            ]
        b, o = statistics.median(times["bf16"]), statistics.median(times["fp8"])
        print(
            f"| {rows} | {b:.1f} ({min(times['bf16']):.1f}-{max(times['bf16']):.1f}) "
            f"| {o:.1f} ({min(times['fp8']):.1f}-{max(times['fp8']):.1f}) "
            f"| {b / o:.2f}x | {rel:.4f} |"
        )


if __name__ == "__main__":
    main()
