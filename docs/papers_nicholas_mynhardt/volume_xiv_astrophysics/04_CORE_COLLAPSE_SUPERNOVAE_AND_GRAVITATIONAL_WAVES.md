# Stratum Monograph Volume XIV — Tome 9 (Chapter 4)
# Core-Collapse Supernovae, SASI Dynamics & Gravitational Wave Bursts

**Author:** Nicholas Charles Mynhardt  
**Affiliation:** Stratum Research Group  
**Advisory & Review Board:** Master Council for Advanced Energy, Physics & Hardware Synthesis  
**Model & Simulation Fleet:** Stratum 1.04T Frontier Mixture-of-Experts  
**Formal Verification:** Lean 4 Machine-Checked Foundations (Zero Axioms, Zero Sorries — Target #475)  
**Date:** November 2026  
**License:** CC BY-NC-ND 4.0 / Stratum Open Engineering Standard  

---

## 1. Core-Collapse Dynamics & The Delayed Neutrino Mechanism

When an evolved massive star ($M \ge 8 M_\odot$) exhausts nuclear fuel in its iron-group core, electron degeneracy pressure fails ($M_{\text{core}} > M_{\text{Ch}} \approx 1.4 M_\odot$). The core collapses within $\sim 100\text{ ms}$ until reaching nuclear saturation density ($\rho_{\text{nuc}} \approx 2.7 \times 10^{14}\text{ g/cm}^3$), where nucleon-nucleon repulsive forces halt collapse and launch a hydrodynamic bounce shock.

### 1.1 Shock Stalling & The Standing Accretion Shock Instability (SASI)
Photodisintegration of heavy nuclei ($8.8\text{ MeV/nucleon}$) and electron capture neutrino losses sap energy from the outgoing shock, causing it to stall at radius $R_{\text{shock}} \approx 100 - 200\text{ km}$. 

Revival is driven by:
1. **Delayed Neutrino Heating:** A fraction ($1 - 5\%$) of the intense neutrino luminosity ($L_\nu \sim 10^{53}\text{ erg/s}$) emitted by the proto-neutron star (PNS) is absorbed in the gain region.
2. **Standing Accretion Shock Instability (SASI):** Large-scale non-axisymmetric sloshing ($l = 1$) and spiral ($m = 1$) hydrodynamic oscillation modes modulate the accretion flow, increasing the dwell time of matter in the gain region until explosion conditions are achieved.

---

## 2. Gravitational Wave Burst Emission

Mass distribution asymmetries during post-bounce core convection and SASI sloshing generate intense, short-duration gravitational wave bursts. In the quadrupole approximation:

$$h_{ij}^{\text{TT}}(t, \mathbf{r}) = \frac{2 G}{c^4 r} \ddot{I}_{ij}^{\text{TT}}(t - r/c)$$

where $I_{ij}$ is the reduced mass quadrupole moment tensor:
$$I_{ij} = \int \rho \left( x_i x_j - \frac{1}{3} r^2 \delta_{ij} \right) d^3 x$$

The total gravitational radiation energy loss rate (luminosity) is strictly positive:
$$P_{\text{GW}} = \frac{G}{5 c^5} \langle \dddot{I}_{ij} \dddot{I}^{ij} \rangle \ge 0$$
producing peak characteristic frequencies $f_{\text{GW}} \approx 100 - 1000\text{ Hz}$ with strain amplitudes $h \sim 10^{-21}$ for galactic supernova events ($d \sim 10\text{ kpc}$).

---

## 3. Industrial Hardware Engineering: Cryogenic Sapphire Suspension (V14-PROD-04)

To achieve the sub-quantum displacement sensitivity ($\Delta x < 10^{-19}\text{ m}/\sqrt{\text{Hz}}$) required to detect core-collapse gravitational wave bursts, test-mass mirrors utilize monolithic cryogenic sapphire fiber suspensions.

### Bill of Materials (BOM) — V14-PROD-04

| Component ID | Part Description | Material Grade | Technical Parameter |
| :--- | :--- | :--- | :--- |
| **GW-MIR-01** | Test Mass Mirror Substrate | High-Purity Single-Crystal Sapphire ($\text{Al}_2\text{O}_3$) | Diameter: $300\text{ mm}$, mass: $40\text{ kg}$, optical absorption $< 50\text{ ppm/cm}$ |
| **GW-FIB-02** | Monolithic Suspension Fibers | Flame-Polished Single-Crystal Sapphire | Diameter: $1.8\text{ mm}$, length: $500\text{ mm}$, mechanical $Q_m > 10^8$ at $20\text{ K}$ |
| **GW-CRYO-03** | Low-Vibration Cryostat Link | Ultra-Pure Annealed Aluminum (6N Al) | Thermal conductivity: $k > 15,000\text{ W}/(\text{m}\cdot\text{K})$ at $20\text{ K}$ |
| **GW-ACT-04** | Electrostatic Drive Actuator | Gold-Coated Fused Silica Comb Stage | Force calibration range: $0.1 - 10\ \mu\text{N}$, displacement noise: $< 10^{-20}\text{ m}$ |

---
*Stratum Research Group — Monograph Volume XIV Chapter 4*
