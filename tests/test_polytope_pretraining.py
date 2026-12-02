from scripts.bench_polytope_pretraining import run_benchmark


def test_polytope_pretraining_homotopy():
    res = run_benchmark(steps=30, batch_size=16, dim=16, seed=0)
    assert res["dense_loss"] >= 0.0
    assert res["moe_loss"] >= 0.0
    assert res["moe_loss"] < 10.0


def test_grouped_tropical_polytope_moe():
    import torch
    from weft.polytope_moe import GroupedTropicalPolytopeMoE

    torch.manual_seed(0)
    gmoe = GroupedTropicalPolytopeMoE(d_model=32, num_groups=4, d_hidden_per_group=16, experts_per_group=4, top_k=2)
    x = torch.randn(8, 32)
    y = gmoe(x)
    assert y.shape == (8, 32)
    assert torch.isfinite(y).all()


def test_molt_loop_block():
    import torch
    from weft.polytope_moe import MoLTLoopBlock

    torch.manual_seed(0)
    blk = MoLTLoopBlock(d_model=32, num_loops=2, num_groups=4)
    x = torch.randn(2, 6, 32)
    y = blk(x)
    assert y.shape == (2, 6, 32)
    assert torch.isfinite(y).all()


def test_e_means_init_anchors():
    import torch
    from weft.polytope_moe import SphericalVoronoiRouter, e_means_init_anchors

    torch.manual_seed(0)
    router = SphericalVoronoiRouter(d_model=16, num_cells=4)
    X = torch.randn(64, 16)
    e_means_init_anchors(router, X, epochs=2, batch_size=16)
    norms = router.unit_anchors().norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones(4), atol=1e-5, rtol=1e-5)


def test_polytope_module_container_roundtrip(tmp_path):
    import torch
    from weft.format import WeftModelContainer
    from weft.polytope_moe import GroupedTropicalPolytopeMoE, MoLTLoopBlock

    gmoe = GroupedTropicalPolytopeMoE(d_model=16, num_groups=2, d_hidden_per_group=8, experts_per_group=2, top_k=1)
    molt = MoLTLoopBlock(d_model=16, num_loops=2, num_groups=2)
    c = WeftModelContainer()
    for k, v in gmoe.state_dict().items():
        c.add_dense_tensor(f"gmoe.{k}", v)
    for k, v in molt.state_dict().items():
        c.add_dense_tensor(f"molt.{k}", v)
    out = tmp_path / "polytope_blocks.weft"
    c.save(str(out))
    loaded = WeftModelContainer.load(str(out))
    assert any(k.startswith("gmoe.") for k in loaded.dense)
    assert any(k.startswith("molt.") for k in loaded.dense)
