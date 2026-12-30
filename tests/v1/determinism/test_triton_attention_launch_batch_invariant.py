# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level check of the batch-invariant launch of Triton unified attention.

Under VLLM_BATCH_INVARIANT on gfx942 the kernel launches narrow programs for a
batch of short queries and wide programs for any other batch. A token must get
the same bits either way: as a decode row, in the tail of a chunked prefill, or
batched with other requests.
"""

import pytest
import torch

from vllm.platforms import current_platform

PAGE = 64
MAX_LEN = 1536


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    # Imported lazily: this module resolves the GPU arch at import time.
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and _on_gfx942()),
    reason="The batch-invariant wide launch is gfx942 only",
)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


@pytest.mark.parametrize(
    "head_size,num_query_heads,num_kv_heads,window",
    [
        (128, 32, 4, (-1, -1)),
        (128, 32, 4, (255, 0)),
        (64, 16, 2, (-1, -1)),
        (128, 8, 8, (-1, -1)),
    ],
)
def test_batch_invariant_launch_keeps_bits(
    monkeypatch, head_size, num_query_heads, num_kv_heads, window
):
    import vllm.v1.attention.ops.triton_unified_attention as ua

    monkeypatch.setattr(ua, "is_batch_invariant", True)
    launches = set()
    orig = ua._batch_invariant_block_m

    def record(*args):
        block_m = orig(*args)
        launches.add(block_m)
        return block_m

    monkeypatch.setattr(ua, "_batch_invariant_block_m", record)

    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(0)

    def rand(*shape):
        x = torch.randn(*shape, dtype=torch.float32, device=device, generator=gen)
        return x.to(torch.bfloat16)

    pages_per_seq = MAX_LEN // PAGE
    k_cache = rand(2 * pages_per_seq, PAGE, num_kv_heads, head_size)
    v_cache = rand(2 * pages_per_seq, PAGE, num_kv_heads, head_size)
    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    seq_len = 1500
    queries = [rand(seq_len, num_query_heads, head_size) for _ in range(2)]

    def run(q, query_lens, seq_ids, kv_lens):
        out = torch.zeros_like(q)
        block_table = torch.stack(
            [
                torch.arange(
                    s * pages_per_seq,
                    (s + 1) * pages_per_seq,
                    dtype=torch.int32,
                    device=device,
                )
                for s in seq_ids
            ]
        )
        cu_seqlens_q = torch.tensor(
            [0] + query_lens, dtype=torch.int32, device=device
        ).cumsum(0, dtype=torch.int32)
        ua.unified_attention(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max(query_lens),
            seqused_k=torch.tensor(kv_lens, dtype=torch.int32, device=device),
            max_seqlen_k=max(kv_lens),
            softmax_scale=head_size**-0.5,
            causal=True,
            alibi_slopes=None,
            window_size=window,
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=one,
            v_descale=one,
        )
        return out

    whole = [run(queries[s], [seq_len], [s], [seq_len]) for s in (0, 1)]

    # A decode row: one query token over its prefix.
    for s in (0, 1):
        for pos in (0, 1, 63, 64, 255, 256, 700, seq_len - 1):
            row = run(queries[s][pos : pos + 1], [1], [s], [pos + 1])
            assert _bits_equal(row, whole[s][pos : pos + 1]), (s, pos)

    # The tail of a chunked or prefix-cached prefill, short and long.
    for s in (0, 1):
        for cut in (seq_len - 2, seq_len - 5, seq_len - 17, 757, 1):
            tail = run(queries[s][cut:], [seq_len - cut], [s], [seq_len])
            assert _bits_equal(tail, whole[s][cut:]), (s, cut)

    # Decode rows alone in a batch, and next to a prefill.
    last = seq_len - 1
    both = run(
        torch.cat([queries[0][last:], queries[1][last:]]),
        [1, 1],
        [0, 1],
        [seq_len, seq_len],
    )
    assert _bits_equal(both[:1], whole[0][last:])
    assert _bits_equal(both[1:], whole[1][last:])
    mixed = run(
        torch.cat([queries[0][last:], queries[1][700:]]),
        [1, seq_len - 700],
        [0, 1],
        [seq_len, seq_len],
    )
    assert _bits_equal(mixed[:1], whole[0][last:])
    assert _bits_equal(mixed[1:], whole[1][700:])

    # Both launches ran, so the comparisons above crossed them.
    assert launches == {
        ua._BI_GFX942_BLOCK_M_NARROW,
        ua._BI_GFX942_BLOCK_M_WIDE,
    }
