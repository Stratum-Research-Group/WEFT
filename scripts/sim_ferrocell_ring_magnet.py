#!/usr/bin/env python3
"""
scripts/sim_ferrocell_ring_magnet.py
Off-axis cylindrical Biot-Savart simulator for an axially magnetized ring magnet (R1 < R2, half-height h)
and exact optical intensity predictors for:
  1. Edge-lit Ferrocell conical diffraction (45-degree extinction aperture -> central "black hole",
     horizontal b_z=0 reversal ring -> bright "plane of inertia" halo).
  2. Green nickel-flake magnetic viewing film (Venetian-blind edge-on extinction when |b_z|->1,
     specular bright green when b_z->0).
"""

from __future__ import annotations

import json
import numpy as np


def cylinder_sheet_field(
    rho: np.ndarray,
    z: np.ndarray,
    R: float,
    h: float,
    n_z: int = 24,
    n_phi: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute normalized (B_rho, B_z) of a thin cylindrical azimuthal surface current sheet
    at radius R, height z' in [-h, h], using midpoint quadrature over (z', phi).
    """
    zp = np.linspace(-h, h, n_z, endpoint=False) + (h / n_z)
    dz = (2.0 * h) / n_z
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False) + (np.pi / n_phi)
    dphi = (2.0 * np.pi) / n_phi

    cos_phi = np.cos(phi)[None, None, :]  # (1, 1, n_phi)
    rho_g = np.asarray(rho, dtype=np.float64)[..., None, None]
    z_g = np.asarray(z, dtype=np.float64)[..., None, None]
    zp_g = zp[None, :, None]

    # Distance^2 from (R cos phi, R sin phi, z') to field point (rho, 0, z)
    dz_diff = z_g - zp_g
    r2 = rho_g ** 2 + R ** 2 - 2.0 * R * rho_g * cos_phi + dz_diff ** 2 + 1e-18
    inv_r3 = r2 ** (-1.5)

    # Biot-Savart: dl = R dphi (-sin phi, cos phi, 0), r - r' = (rho - R cos phi, -R sin phi, z - z')
    # (dl x (r - r'))_rho = R dphi * cos phi * (z - z')
    # (dl x (r - r'))_z   = R dphi * (R - rho cos phi)
    dB_rho = R * dz * dphi * cos_phi * dz_diff * inv_r3
    dB_z = R * dz * dphi * (R - rho_g * cos_phi) * inv_r3

    B_rho = np.sum(dB_rho, axis=(-2, -1))
    B_z = np.sum(dB_z, axis=(-2, -1))
    return B_rho, B_z


def simulate_ring_ferrocell(
    R1: float = 0.010,
    R2: float = 0.025,
    h: float = 0.005,
    z_plane: float = 0.006,
    rho_max: float = 0.035,
    num_r: int = 71,
) -> dict:
    """Compute radial cross-section across rho in [0, rho_max] at height z_plane above magnet center."""
    rhos = np.linspace(0.0, rho_max, num_r)
    zs = np.full_like(rhos, z_plane)

    br2, bz2 = cylinder_sheet_field(rhos, zs, R2, h)
    br1, bz1 = cylinder_sheet_field(rhos, zs, R1, h)
    B_rho = br2 - br1
    B_z = bz2 - bz1
    B_mag = np.sqrt(B_rho ** 2 + B_z ** 2 + 1e-30)
    b_rho = B_rho / B_mag
    b_z = B_z / B_mag

    # Conical diffraction acceptance for horizontal LED ring (alpha in [0, 2pi)):
    # Solvable iff |b_z| <= |b_rho| <=> 2 * b_z^2 <= 1; Jacobian intensity ~ 1 / sqrt(|b_rho|^2 - b_z^2) capped
    can_scatter = (2.0 * (b_z ** 2)) <= 1.0
    ferro_intensity = np.where(
        can_scatter,
        1.0 / np.sqrt(np.maximum(np.abs(b_rho) ** 2 - b_z ** 2, 0.05)),
        0.0,
    )
    film_reflectance = b_rho ** 2  # green nickel flakes lie flat where b_z -> 0

    return {
        "rho_mm": (rhos * 1000.0).tolist(),
        "B_rho": B_rho.tolist(),
        "B_z": B_z.tolist(),
        "b_z": b_z.tolist(),
        "ferro_intensity": ferro_intensity.tolist(),
        "film_reflectance": film_reflectance.tolist(),
        "z_plane_mm": z_plane * 1000.0,
        "R1_mm": R1 * 1000.0,
        "R2_mm": R2 * 1000.0,
    }


if __name__ == "__main__":
    res = simulate_ring_ferrocell()
    dark_radii = [r for r, i in zip(res["rho_mm"], res["ferro_intensity"]) if i == 0.0]
    bright_idx = int(np.argmax(res["ferro_intensity"]))
    print(json.dumps({
        "z_plane_mm": res["z_plane_mm"],
        "central_black_hole_rho_mm": [min(dark_radii), max(dark_radii)] if dark_radii else [],
        "peak_plane_of_inertia_rho_mm": round(res["rho_mm"][bright_idx], 2),
        "peak_ferro_intensity": round(res["ferro_intensity"][bright_idx], 4),
    }, indent=2))
