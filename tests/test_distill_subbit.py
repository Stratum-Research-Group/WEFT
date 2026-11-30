"""
FIX 16 regression test: distilled sub-bit scales must actually train.

The old distill_subbit pipeline created h/l/g as loose nn.Parameters and copied
the reconstructed weight into module.weight once, before the loop. The KD loss
never read those parameters (p.grad was None) and the model never saw an update.
This test checks the fixed helper end to end on a toy teacher/student pair:
gradients reach the scales, they move, and the frozen bitboards do not.
"""
import copy

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from weft.distill_subbit import make_trainable_subbit


def _toy_pair(d_in=64, d_out=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    teacher = nn.Linear(d_in, d_out)
    with torch.no_grad():
        teacher.weight.copy_(torch.randn(d_out, d_in, generator=g) * 0.1)
    return teacher


def test_scales_actually_train():
    teacher = _toy_pair()
    student = make_trainable_subbit(_toy_pair(), device="cpu", base_rank=32)

    bitboards_before = [p.clone() for p in student.u_packed] + [p.clone() for p in student.v_packed]

    params = [p for plist in (student.scale_h, student.scale_l, student.scale_g) for p in plist]
    assert all(p.requires_grad for p in params)
    opt = torch.optim.AdamW(params, lr=5e-3)

    g = torch.Generator().manual_seed(1)
    scales_before = [p.detach().clone() for p in params]
    # Fixed batch, so the loss trace measures training rather than sampling noise.
    x = torch.randn(32, 64, generator=g)
    with torch.no_grad():
        t = teacher(x)
    losses = []
    for _ in range(25):
        loss = (student(x) - t).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    # 1. Gradients reached every scale (the old pipeline: p.grad was None).
    assert all(p.grad is not None for p in params)
    # 2. The scales moved.
    assert any(not torch.equal(b, p.detach()) for b, p in zip(scales_before, params))
    # 3. The bitboards stayed frozen.
    after = [p for p in student.u_packed] + [p for p in student.v_packed]
    assert all(torch.equal(b, a) for b, a in zip(bitboards_before, after))
    # 4. The loss actually went down (it could never move before).
    assert losses[-1] < losses[0], f"loss did not train: {losses[0]:.4f} -> {losses[-1]:.4f}"
