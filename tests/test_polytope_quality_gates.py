from scripts.bench_polytope_quality_gates import run_benchmark


def test_polytope_quality_gates_hierarchy():
    rows = {r["method"]: r for r in run_benchmark(seed=42)}

    # All methods must preserve safe reconstruction norm bounds [0.2, 2.0] (Gate G7)
    for m, r in rows.items():
        assert 0.2 <= r["norm_ratio"] <= 2.0, f"{m} norm_ratio out of bounds: {r}"

    # Monotonic output-error reduction across upgrades
    assert rows["hypercube_p2_itq10"]["output_rel_err"] < rows["hypercube_p1_itq3"]["output_rel_err"]
    assert rows["riemannian_p2_refit"]["output_rel_err"] < rows["hypercube_p2_itq10"]["output_rel_err"]
    assert rows["e8_lattice_polytope"]["output_rel_err"] < rows["riemannian_p2_refit"]["output_rel_err"]

    # Gate G7 thresholds met cleanly by E8 polytope quantizer
    assert rows["e8_lattice_polytope"]["rel_fro"] < 0.50
    assert rows["e8_lattice_polytope"]["weight_cosine"] > 0.85
