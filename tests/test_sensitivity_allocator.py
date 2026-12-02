import torch
from weft.sensitivity_allocator import allocate_ranks_by_sensitivity


def test_sensitivity_allocator_prioritizes_critical_layers():
    torch.manual_seed(99)
    # 3 layers with identical weight shape (128x128) but sharply different functional energy
    # Layer A: strong activations (critical), Layer B: medium, Layer C: near-zero redundant activations
    weights = {
        "layer.critical": torch.randn(128, 128) * 0.08,
        "layer.medium": torch.randn(128, 128) * 0.04,
        "layer.low_impact": torch.randn(128, 128) * 0.01,
    }
    x_crit = torch.randn(64, 128)
    x_med = torch.randn(64, 128) * 0.5
    # Low impact: mostly aligned along small subset with tiny scale
    x_low = torch.randn(64, 128) * 0.1
    # Make layer.critical higher rank/harder to approximate than rank-1 dominated low_impact
    u = torch.randn(128, 1)
    v = torch.randn(1, 128)
    weights["layer.low_impact"] = (u @ v) * 0.2  # rank-1 -> rank 32 already captures 100%!

    activations = {
        "layer.critical": x_crit,
        "layer.medium": x_med,
        "layer.low_impact": x_low,
    }

    allocated = allocate_ranks_by_sensitivity(
        weights,
        activations,
        target_avg_bpw=2.0,
        candidate_ranks=(32, 64, 128),
        num_paths=1,
        itq_iterations=4,
    )
    assert allocated["layer.low_impact"] == 32, f"Rank-1 layer should stay at min rank 32, got {allocated}"
    assert allocated["layer.critical"] > allocated["layer.low_impact"], (
        f"Critical full-rank layer must receive strictly higher rank: {allocated}"
    )
