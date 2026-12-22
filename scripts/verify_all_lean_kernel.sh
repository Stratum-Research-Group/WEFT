#!/usr/bin/env bash
set -e

NO_CACHE_FLAG=""
JOBS_FLAG=""

ALL_FLAG=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-cache)
      NO_CACHE_FLAG="--no-cache"
      shift
      ;;
    --jobs|-j)
      JOBS_FLAG="--jobs $2"
      shift 2
      ;;
    --all)
      ALL_FLAG=1
      shift
      ;;
    *)
      echo "Unknown option: $1"
      exit 2
      ;;
  esac
done

if [[ "$ALL_FLAG" -eq 1 ]]; then
  exec python3 scripts/lean_verification_gates.py
fi

echo "=========================================================================="
echo "    WEFT Automated Lean 4 Kernel & #print axioms Verification Harness     "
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
  "formal/QuantumSpinHallBHZInvariants.lean"
  "formal/NonAbelianMooreReadInvariants.lean"
  "formal/ChiralPWaveSuperconductorInvariants.lean"
  "formal/WeylSemimetalChiralAnomalyInvariants.lean"
  "formal/DiracSemimetalSymmetryInvariants.lean"
  "formal/NodalLineDrumheadInvariants.lean"
  "formal/QuantumSpinLiquidGaugeInvariants.lean"
  "formal/KitaevHoneycombSolvableInvariants.lean"
  "formal/SpinIceMonopoleCoulombInvariants.lean"
  "formal/MagneticSkyrmionTopologicalHallInvariants.lean"
  "formal/SuperfluidHeliumQuantizedVortexInvariants.lean"
  "formal/SuperfluidHelium3TripletPairingInvariants.lean"
  "formal/BogoliubovRotonLandauInvariants.lean"
  "formal/SecondSoundVortexTangleInvariants.lean"
  "formal/GrossPitaevskiiSolitonInvariants.lean"
  "formal/BoseHubbardMottTransitionInvariants.lean"
  "formal/EfimovUniversalDiscreteScalingInvariants.lean"
  "formal/UnitaryFermiGasBertschInvariants.lean"
  "formal/JaynesCummingsVacuumRabiInvariants.lean"
  "formal/DickeSuperradiantPhaseTransitionInvariants.lean"
  "formal/OptomechanicalSidebandCoolingInvariants.lean"
  "formal/RydbergBlockadeRadiusInvariants.lean"
  "formal/QuantumErrorCorrectionCSSInvariants.lean"
  "formal/MagicStateDistillationInvariants.lean"
  "formal/TopologicalSurfaceCodeLatticeSurgeryInvariants.lean"
  "formal/QuantumCircuitNielsenComplexityInvariants.lean"
  "formal/LandauerErasureThermodynamicsInvariants.lean"
  "formal/QuantumCarnotCurzonAhlbornInvariants.lean"
  "formal/QuantumBatterySuperradiantChargingInvariants.lean"
  "formal/QuantumTrajectoryContinuousMeasurementInvariants.lean"
  "formal/UnruhEffectAcceleratedDetectorInvariants.lean"
  "formal/EntanglementHarvestingVacuumInvariants.lean"
  "formal/HawkingPageCurveIslandInvariants.lean"
  "formal/TraversableWormholeTeleportationInvariants.lean"
  "formal/AdSCFTDictionaryRenormalizationInvariants.lean"
  "formal/RyuTakayanagiMinimalSurfaceInvariants.lean"
  "formal/SYKQuantumChaosSchwarzianInvariants.lean"
  "formal/ChernSimonsKauffmanBracketInvariants.lean"
  "formal/PhononicBandgapTopologicalAcousticsInvariants.lean"
  "formal/CircuitQuantumAcoustodynamicsInvariants.lean"
  "formal/OptomechanicalGroundStateSqueezingInvariants.lean"
  "formal/PhononBlockadeNonClassicalStatesInvariants.lean"
  "formal/QuantumCoherenceWorkExtractionInvariants.lean"
  "formal/NanoscaleLandauerDissipationInvariants.lean"
  "formal/AutonomousQuantumAbsorptionRefrigeratorInvariants.lean"
  "formal/AnomalousThermalRectificationDiodeInvariants.lean"
  "formal/EigenstateThermalizationHypothesisInvariants.lean"
  "formal/ManyBodyLocalizationLBitsInvariants.lean"
  "formal/QuantumManyBodyScarsPXPInvariants.lean"
  "formal/OperatorGrowthKrylovComplexityInvariants.lean"
)

# Check each file via parallel + cached Python runner enforcing `#print axioms <= std`
exec python3 scripts/run_lean_kernel_harness.py $NO_CACHE_FLAG $JOBS_FLAG "${TARGET_FILES[@]}"
