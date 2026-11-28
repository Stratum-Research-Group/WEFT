#!/usr/bin/env bash
set -e

echo "=========================================================================="
echo "    WEFT Automated Lean 4 Pure-Core Kernel Verification Harness          "
echo "=========================================================================="

TARGET_FILES=(
  "formal/AcousticRFInvariants.lean"
  "formal/AcousticMetamaterialInvariants.lean"
  "formal/GorkovRadiationInvariants.lean"
  "formal/RFWaveguideInvariants.lean"
  "formal/PlasmaMHDInvariants.lean"
  "formal/ReconnectionScalingInvariants.lean"
  "formal/SpitzerTransportInvariants.lean"
  "formal/GyrokineticTurbulenceInvariants.lean"
  "formal/BlandfordZnajekInvariants.lean"
  "formal/AccretionThermodynamicsInvariants.lean"
  "formal/PulsarElectrodynamicsInvariants.lean"
  "formal/SupernovaGravitationalInvariants.lean"
  "formal/SeismicWaveInvariants.lean"
  "formal/PlanetaryDynamoInvariants.lean"
  "formal/MantleConvectionInvariants.lean"
  "formal/InnerCoreAnisotropyInvariants.lean"
  "formal/AnyonBraidingInvariants.lean"
  "formal/TransmonCircuitQEDInvariants.lean"
  "formal/MajoranaZeroModeInvariants.lean"
  "formal/JarzynskiFluctuationInvariants.lean"
  "formal/ThermodynamicUncertaintyInvariants.lean"
  "formal/KerrMicrocombInvariants.lean"
  "formal/HighHarmonicCutoffInvariants.lean"
  "formal/DissipativeKerrSolitonInvariants.lean"
  "formal/QuarkGluonHydroInvariants.lean"
  "formal/ChiralMagneticInvariants.lean"
  "formal/JetQuenchingBDMPSInvariants.lean"
  "formal/GravitationalWaveRingdownInvariants.lean"
  "formal/HawkingThermodynamicsInvariants.lean"
  "formal/PenroseSingularityInvariants.lean"
  "formal/CosmicInflationInvariants.lean"
  "formal/CMBPolarizationInvariants.lean"
  "formal/BigBangNucleosynthesisInvariants.lean"
  "formal/StabilizerSurfaceCodeInvariants.lean"
  "formal/QuantumTeleportationInvariants.lean"
  "formal/QuantumKeyDistributionInvariants.lean"
  "formal/BCSSuperconductivityInvariants.lean"
  "formal/GinzburgLandauAbrikosovInvariants.lean"
  "formal/TKNNQuantumHallInvariants.lean"
  "formal/TopologicalInsulatorZ2Invariants.lean"
  "formal/LaughlinFractionalHallInvariants.lean"
)

TOTAL_COUNT=0
PASSED_COUNT=0

for f in "${TARGET_FILES[@]}"; do
  TOTAL_COUNT=$((TOTAL_COUNT + 1))
  if [ ! -f "$f" ]; then
    echo "❌ Missing file: $f"
    exit 1
  fi
  
  # Check for sorry or axiom
  if grep -q -w "sorry" "$f"; then
    echo "❌ Sorry found in $f"
    exit 1
  fi
  if grep -q -w "axiom" "$f"; then
    echo "❌ Axiom found in $f"
    exit 1
  fi
  
  # Run Lean kernel typechecker
  if lean "$f"; then
    echo "  [PASS] $f (Zero Axioms, Zero Sorries, Machine-Checked)"
    PASSED_COUNT=$((PASSED_COUNT + 1))
  else
    echo "❌ Kernel check failed on $f"
    exit 1
  fi
done

echo "=========================================================================="
echo "✅ All $PASSED_COUNT / $TOTAL_COUNT targets compiled and verified cleanly with Lean 4 kernel!"
echo "=========================================================================="
