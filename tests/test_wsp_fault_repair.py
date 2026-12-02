import numpy as np
import torch

from weft.e8_polytope import quantize_linear_e8_incoherent
from weft.format import WeftModelContainer
from weft.wsp_audit import audit_weft_container, repair_weft_container


def test_wsp_fault_detection_and_zero_gradient_repair():
    torch.manual_seed(42)
    W = torch.randn(16, 32)
    layer = quantize_linear_e8_incoherent(W, seed=1)
    c = WeftModelContainer()
    c.add_incoherent_e8_linear("proj", layer)

    assert audit_weft_container(c) == []

    # Inject targeted weight-space faults: NaN, collapsed 0, and extreme spike
    sh = c.e8_layers["proj"]["scale_h"].copy()
    sh[0] = np.nan
    sh[1] = 0.0
    sh[2] = 1e4
    c.e8_layers["proj"]["scale_h"] = sh

    findings = audit_weft_container(c)
    assert len(findings) == 1
    assert findings[0]["layer"] == "proj"
    assert findings[0]["nan"] == 1
    assert findings[0]["nonpos"] == 1
    assert findings[0]["spike"] == 1

    repaired_count = repair_weft_container(c)
    assert repaired_count == 3
    assert audit_weft_container(c) == []

    restored = c.get_e8_linear("proj")
    y = restored(torch.randn(2, 32))
    assert torch.isfinite(y).all()


def test_wsp_dead_facet_detector():
    from weft.polytope_moe import TropicalPolytopeMoE
    from weft.wsp_audit import audit_polytope_moe_dead_facets

    moe = TropicalPolytopeMoE(d_model=16, d_hidden=32, num_experts=4, top_k=2)
    assert audit_polytope_moe_dead_facets(moe) == []
    with torch.no_grad():
        moe.experts[2].facet_a.weight.zero_()
    assert audit_polytope_moe_dead_facets(moe) == [2]
