#!/usr/bin/env bash
# scripts/verify_lean_public.sh
# Public, self-contained Lean 4 + Mathlib verifier for WEFT.
# Anyone can run this from a fresh clone after installing elan/lean4.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "========================================================================"
echo " WEFT Public Formal Verification Suite (Zero-Trust Reproducible Check)"
echo "========================================================================"
echo "Toolchain: $(cat lean-toolchain)"
lean --version

if [ ! -d ".lake/packages/mathlib/.lake/build" ]; then
  echo "[1/5] Fetching prebuilt Mathlib oleans via lake exe cache get..."
  lake exe cache get
else
  echo "[1/5] Mathlib build cache present."
fi

echo "[2/5] Static AST audit (comment-stripped active sorry / custom axiom scan)..."
python3 scripts/audit_lean_axioms.py

echo "[3/5] Honest proof-inventory classification (Mathlib vs Pure-Core vs Template)..."
python3 scripts/verify_mathlib_proof_integrity.py

echo "[4/5] Full Lean 4 kernel build across all registered libraries (FormalSuite + RealConjectures)..."
BUILD_LOG=$(mktemp)
lake build FormalSuite RealConjectures 2>&1 | tee "$BUILD_LOG"
if grep -q "warning:" "$BUILD_LOG"; then
  echo "ERROR: Lean build emitted warnings!"
  rm -f "$BUILD_LOG"
python3 scripts/verify_mathlib_proof_integrity.py --require-zero-pure-core
  exit 1
fi
rm -f "$BUILD_LOG"
python3 scripts/verify_mathlib_proof_integrity.py --require-zero-pure-core

echo "[5/5] #print axioms verification against standard CIC foundations..."
python3 scripts/check_lean_axioms.py \
  formal/SpectralDecayTheorems.lean \
  formal/LittleBitTheorems.lean \
  formal/TernaryQuantizationBounds.lean \
  formal/BitboardTheorems.lean \
  formal/DualPathAlignment.lean \
  formal/AsymptoticBPW.lean \
  formal/EntropyGateTheorems.lean \
  formal/TreeAttentionTheorems.lean \
  formal/MoERoutingInvariants.lean \
  formal/PolytopeMoEInvariants.lean \
  formal/LatticeQuantizationInvariants.lean \
  formal/VoronoiDelaunayQuantizationInvariants.lean \
  formal/TropicalPolytopeInvariants.lean \
  formal/PolytopeRMSNormInvariants.lean \
  formal/real_conjectures/PopcountGemvInvariants.lean \
  formal/real_conjectures/TernaryPopcountInvariants.lean \
  formal/real_conjectures/SoftmaxInvariants.lean \
  formal/real_conjectures/SwiGLUInvariants.lean \
  formal/RingMagnetFerrocellOpticsInvariants.lean \
  formal/HadamardIncoherenceInvariants.lean \
  formal/LeechLatticeGolayInvariants.lean \
  formal/WeightSpaceProgrammingInvariants.lean \
  formal/MultiHeadLatentAttentionInvariants.lean \
  formal/Gemma26BMoEInvariants.lean \
  formal/StreamingAdapterInvariants.lean \
  formal/ZeroMemoryAsymptotics.lean \
  formal/DimensionalityTheorems.lean \
  formal/ReasoningEntropyBounds.lean \
  formal/ZipfTheorems.lean \
  formal/MultimodalTheorems.lean \
  formal/AudioCrossAttentionInvariants.lean \
  formal/SpatialVisionInvariants.lean \
  formal/CodingSyntaxInvariants.lean \
  formal/MusicAutoregressiveInvariants.lean

echo "========================================================================"
echo " VERIFIED: 100% of registered WEFT Lean modules compiled cleanly with"
echo " zero sorry, zero custom axioms, and full reproducible checks."
echo "========================================================================"
