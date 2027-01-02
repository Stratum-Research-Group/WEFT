import torch
import torch.nn as nn

from weft.distill_subbit import distill_subbit_module_scales, make_trainable_subbit


def test_distill_subbit_scale_gradients_flow_and_reduce_kl():
    torch.manual_seed(2026)
    d_in, d_hid, vocab = 64, 64, 32

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(d_in, d_hid, bias=False)
            self.head = nn.Linear(d_hid, vocab, bias=False)

        def forward(self, x):
            return self.head(torch.tanh(self.proj(x)))

    teacher = TinyLM()
    student = TinyLM()
    student.load_state_dict(teacher.state_dict())

    student.proj = make_trainable_subbit(student.proj, torch.device("cpu"), base_rank=32, num_paths=2, itq_iterations=8)
    u_before = [p.clone() for p in student.proj.u_packed]
    v_before = [p.clone() for p in student.proj.v_packed]

    batches = [torch.randn(16, d_in) for _ in range(4)]
    losses = distill_subbit_module_scales(teacher, student, batches, steps=25, lr=2e-2)

    assert len(losses) == 25
    assert losses[-1] < losses[0], f"KL loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Bitboards must remain 100% frozen
    for p0, p1 in zip(u_before, student.proj.u_packed):
        assert torch.equal(p0, p1)
    for p0, p1 in zip(v_before, student.proj.v_packed):
        assert torch.equal(p0, p1)
