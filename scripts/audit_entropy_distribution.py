#!/usr/bin/env python3
"""
NIST SP 800-90B Health Tests & Shannon Entropy Diagnostic Tool
Stratum Research Group — Offline Cryptographic Audit Utility
"""

import sys
import math
import collections

def shannon_entropy_bytes(data: bytes) -> float:
    if not data:
        return 0.0
    counts = collections.Counter(data)
    total = len(data)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy

def repetition_count_test(data: bytes, cutoff: int = 30) -> bool:
    """NIST SP 800-90B Repetition Count Test."""
    if not data:
        return True
    current = data[0]
    count = 1
    for b in data[1:]:
        if b == current:
            count += 1
            if count >= cutoff:
                return False
        else:
            current = b
            count = 1
    return True

def adaptive_proportion_test(data: bytes, window: int = 512, cutoff: int = 325) -> bool:
    """NIST SP 800-90B Adaptive Proportion Test (simplified byte check)."""
    if len(data) < window:
        return True
    for i in range(0, len(data) - window + 1, window):
        block = data[i:i+window]
        target = block[0]
        matches = sum(1 for b in block if b == target)
        if matches >= cutoff:
            return False
    return True

def main():
    print("=== NIST SP 800-90B & Shannon Entropy Offline Diagnostic ===")
    # Test with 4096 bytes from /dev/urandom as baseline
    try:
        with open("/dev/urandom", "rb") as f:
            sample = f.read(4096)
    except Exception as e:
        print(f"Error reading local entropy: {e}")
        sys.exit(1)

    entropy = shannon_entropy_bytes(sample)
    rc_pass = repetition_count_test(sample)
    ap_pass = adaptive_proportion_test(sample)

    print(f"Sample Size: {len(sample)} bytes")
    print(f"Empirical Shannon Entropy: {entropy:.6f} bits/byte (Ideal: 8.000000)")
    print(f"Repetition Count Test: {'PASS' if rc_pass else 'FAIL'}")
    print(f"Adaptive Proportion Test: {'PASS' if ap_pass else 'FAIL'}")

    if entropy >= 7.90 and rc_pass and ap_pass:
        print("✅ Entropy Health Check Passed.")
        sys.exit(0)
    else:
        print("❌ Entropy Health Check Failed.")
        sys.exit(1)

if __name__ == "__main__":
    main()
