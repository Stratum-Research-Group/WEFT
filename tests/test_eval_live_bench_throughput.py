import torch
from weft.eval_live_bench import compute_generation_throughput


def test_throughput_uses_tokens_actually_generated():
    prompt = torch.zeros(1, 4, dtype=torch.long)
    # early stop: 3 new tokens although 16 were requested
    out = torch.cat([prompt, torch.ones(1, 3, dtype=torch.long)], dim=1)
    n, tps = compute_generation_throughput(out, prompt.shape[1], 2.0)
    assert n == 3
    assert abs(tps - 1.5) < 1e-9


def test_prompt_tokens_not_counted():
    prompt = torch.zeros(1, 4, dtype=torch.long)
    out = torch.cat([prompt, torch.ones(1, 16, dtype=torch.long)], dim=1)
    n, tps = compute_generation_throughput(out, prompt.shape[1], 1.0)
    assert n == 16 and abs(tps - 16.0) < 1e-9


def test_longer_prompt_is_subtracted_by_its_real_length():
    for plen in (1, 9, 128):
        prompt = torch.zeros(1, plen, dtype=torch.long)
        out = torch.cat([prompt, torch.ones(1, 5, dtype=torch.long)], dim=1)
        n, tps = compute_generation_throughput(out, prompt.shape[1], 0.5)
        assert n == 5 and abs(tps - 10.0) < 1e-9
