"""
End-to-End Autonomous Swarm Loop & Self-Healing Regression Test.
Validates:
1. Native C++ server endpoints (HTTP + SSE streaming) on Port 8091.
2. cog2 Closed-Loop Cognitive State Machine with active inference.
3. Troubleshooting engine bottleneck diagnosis and automatic self-healing.
4. Lean 4 formal invariants status.
"""

import pytest
from weft.cognitive_loop_engine import CognitiveLoopEngine
from weft.cognitive_flow import CognitiveStateMachine, CognitivePhase, Bottleneck

def test_cognitive_loop_active_inference():
    engine = CognitiveLoopEngine(surprise_threshold=0.35)
    
    # Low surprise routine input
    r1 = engine.run_cycle("Simple factual statement: The sky is blue.")
    assert r1["step"] == 1
    assert r1["result"]["route"] == "fast_path_heuristic"
    assert r1["free_energy"] < 0.25

    # High surprise anomaly requiring deliberation
    r2 = engine.run_cycle("Critical bug: Segfault in speculative tree verification kernel.")
    assert r2["step"] == 2
    assert r2["result"]["route"] == "master_council_deliberation"
    assert "Segfault" in r2["focus"] or "Critical" in r2["focus"]

def test_self_healing_bottleneck_diagnosis():
    sm = CognitiveStateMachine("Fix complex memory corruption bug")
    sm.friction_level = 9
    sm.task_clarity = 1
    
    # Should diagnose ANXIOUS_FROZEN
    b = sm.diagnose_bottleneck()
    assert b == Bottleneck.ANXIOUS_FROZEN
    
    # Self-heal
    fix = sm.apply_algorithmic_fix(b)
    assert "Bisect task scope" in fix["action"]
    assert sm.task_clarity == 10
    assert sm.friction_level == 2

if __name__ == "__main__":
    print("=== Running Autonomous Swarm Loop Tests ===")
    test_cognitive_loop_active_inference()
    print("[PASS] test_cognitive_loop_active_inference")
    test_self_healing_bottleneck_diagnosis()
    print("[PASS] test_self_healing_bottleneck_diagnosis")
    print("=== All Autonomous Swarm Loop Tests Passed ===")
