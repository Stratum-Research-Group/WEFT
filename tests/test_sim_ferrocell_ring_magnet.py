import numpy as np

from scripts.sim_ferrocell_ring_magnet import simulate_ring_ferrocell


def test_ferrocell_ring_magnet_black_hole_and_plane_of_inertia():
    # Just above the ring top face (h=5mm -> z_plane=7mm inside the bore / over face)
    sim = simulate_ring_ferrocell(R1=0.010, R2=0.025, h=0.005, z_plane=0.0055, rho_max=0.035, num_r=71)

    # On-axis radial field is zero by rotational symmetry
    assert abs(sim["B_rho"][0]) < 1e-12
    # Center of ring at z=0/5.5mm has negative (reversed) B_z inside the inner bore
    assert sim["B_z"][0] < 0.0
    # Steep axial vector at rho=0 creates exact Ferrocell conical-scattering extinction ("black hole")
    assert sim["ferro_intensity"][0] == 0.0
    assert sim["film_reflectance"][0] < 1e-10

    # Moving radially outward crosses the neutral zone b_z = 0 (plane of inertia halo)
    bz_arr = np.array(sim["B_z"])
    assert np.any(bz_arr > 0.0), "Outer region above ring face must flip positive in B_z"
    ferro = np.array(sim["ferro_intensity"])
    assert ferro.max() > 1.0, "Bright caustic peak must appear along the b_z=0 reversal band"
