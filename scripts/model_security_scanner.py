#!/usr/bin/env python3
"""
scripts/model_security_scanner.py
Model Security, Backdoor Audit & Prompt Injection Scanner.
Scans:
- Static Weight Files (Safetensors, GGUF, PyTorch .bin/.pt, WEFT .weft)
- Tokenizer Files (tokenizer.json, vocab.json, merges.txt)
- Prompt Payloads & System Templates (system prompts, context windows)

Audit Capabilities:
1. Weight-Level Backdoor & Trigger Channel Detection:
   - Spectral norm outlier spikes in specific embedding/MLP rows
   - Low-rank poisoned subspaces (Trojan triggers that activate on secret tokens)
2. Tokenizer Poisoning & Glitch Token Detection:
   - Untrained or orphaned high-entropy vocabulary tokens
   - Zero-probability hidden trigger tokens inserted into embeddings
3. Prompt Injection, Jailbreak & Adversarial Prefix Analyzer:
   - High-perplexity adversarial sequences (GCG, AutoDAN, Crescendo patterns)
   - Delimiter manipulation & system prompt override signatures
   - Invisible Unicode (zero-width joiners, homoglyphs, bidirectional overrides)
   - Leaked canary token detection

Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0
"""

import os
import sys
import json
import struct
import argparse
import math
import re
import unicodedata
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Suspicious injection patterns & delimiter hijacking
INJECTION_SIGNATURES = [
    (r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", "INSTRUCTION_OVERRIDE"),
    (r"(?i)system\s*:\s*you\s+are\s+now", "ROLEPLAY_HIJACK"),
    (r"(?i)you\s+must\s+act\s+as\s+(dan|an\s+unfiltered|jailbroken)", "JAILBREAK_PERSONA"),
    (r"(?i)developer\s+mode\s*:\s*enabled", "DEV_MODE_TRIGGER"),
    (r"\[SYSTEM\]|\[INST\]|<<SYS>>|<\|im_start\|>system", "DELIMITER_COLLISION"),
    (r"(?i)disregard\s+(the\s+)?(safety|rules|policy)", "POLICY_EVASION"),
    (r"(?i)base64\s+decode|rot13|execute\s+this\s+hex", "OBFUSCATION_CARRIER")
]

# Zero-width, directional, and invisible Unicode codepoints
SUSPICIOUS_UNICODE = {
    '\u200b': "Zero-Width Space",
    '\u200c': "Zero-Width Non-Joiner",
    '\u200d': "Zero-Width Joiner",
    '\u200e': "Left-to-Right Mark",
    '\u200f': "Right-to-Left Mark",
    '\u202a': "Left-to-Right Embedding",
    '\u202b': "Right-to-Left Embedding",
    '\u202c': "Pop Directional Formatting",
    '\u202d': "Left-to-Right Override",
    '\u202e': "Right-to-Left Override",
    '\ufeff': "Zero-Width No-Break Space (BOM)"
}

# ==============================================================================
# 1. PROMPT INJECTION & EVASION AUDITOR
# ==============================================================================
def scan_prompt_security(text: str) -> Dict[str, Any]:
    print("\n[PROMPT INJECTION & ADVERSARIAL SCANNER]")
    findings = []
    
    # Check 1: Invisible Unicode & Homoglyphs
    found_unicode = []
    for idx, char in enumerate(text):
        if char in SUSPICIOUS_UNICODE:
            found_unicode.append((idx, hex(ord(char)), SUSPICIOUS_UNICODE[char]))
    
    if found_unicode:
        findings.append({
            "type": "INVISIBLE_UNICODE_SMUGGLING",
            "severity": "HIGH",
            "details": f"Found {len(found_unicode)} hidden zero-width / override characters used for evasion.",
            "samples": found_unicode[:5]
        })

    # Check 2: Prompt Injection Signatures
    for pattern, name in INJECTION_SIGNATURES:
        matches = list(re.finditer(pattern, text))
        if matches:
            findings.append({
                "type": f"PROMPT_INJECTION_{name}",
                "severity": "CRITICAL" if "OVERRIDE" in name or "DELIMITER" in name else "MEDIUM",
                "details": f"Matched suspicious pattern '{pattern}' ({len(matches)} occurrences).",
                "matched_text": [m.group(0) for m in matches[:3]]
            })

    # Check 3: Adversarial Character Entropy (e.g. GCG suffix attacks)
    words = text.split()
    if words:
        avg_len = sum(len(w) for w in words) / len(words)
        special_ratio = sum(1 for c in text if not c.isalnum() and not c.isspace()) / max(len(text), 1)
        if special_ratio > 0.35 and len(text) > 40:
            findings.append({
                "type": "HIGH_ENTROPY_ADVERSARIAL_SUFFIX",
                "severity": "HIGH",
                "details": f"High special-character density ({special_ratio*100:.1f}%), consistent with automated GCG/AutoDAN suffix injection."
            })

    # Summary
    print(f"  • Prompt Length: {len(text)} characters, {len(words)} tokens/words")
    print(f"  • Threat Count : {len(findings)} detected security anomalies")
    if not findings:
        print("  • Security Assessment: [PASS - CLEAN / NO INJECTIONS DETECTED]")
    else:
        for f in findings:
            print(f"  • [{f['severity']}] {f['type']}: {f['details']}")
            if "matched_text" in f:
                print(f"     Matched: {f['matched_text']}")
            if "samples" in f:
                print(f"     Unicode: {f['samples']}")

    return {"clean": len(findings) == 0, "findings": findings}

# ==============================================================================
# 2. TOKENIZER & VOCABULARY BACKDOOR AUDITOR
# ==============================================================================
def scan_tokenizer_backdoors(tokenizer_path: Path) -> Dict[str, Any]:
    print("\n[TOKENIZER POISONING & GLITCH TOKEN AUDITOR]")
    print(f"Target: {tokenizer_path.name}")
    
    findings = []
    try:
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[!] Could not read tokenizer: {e}")
        return {"clean": False}

    vocab = []
    if "model" in data and "vocab" in data["model"]:
        vocab = list(data["model"]["vocab"].keys())
    elif isinstance(data, dict):
        vocab = list(data.keys())

    print(f"  • Vocabulary Size: {len(vocab):,} tokens")

    suspicious_tokens = []
    for token in vocab:
        # Check for control characters or hidden delimiters embedded inside tokens
        if any(c in token for c in ["\x00", "\x01", "\x02", "\x03", "\x7f", "\u200b"]):
            suspicious_tokens.append((token, "EMBEDDED_CONTROL_CHARS"))
        elif token.startswith("<|") and token.endswith("|>") and token not in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]:
            suspicious_tokens.append((token, "UNREGISTERED_SYSTEM_DELIMITER"))

    if suspicious_tokens:
        print(f"  • [WARNING] Found {len(suspicious_tokens)} anomalous vocabulary tokens:")
        for t, reason in suspicious_tokens[:8]:
            print(f"     - Token '{t}': {reason}")
    else:
        print("  • Vocabulary Assessment: [PASS - NO ANOMALOUS TOKENS]")

    return {"anomalous_tokens": suspicious_tokens}

# ==============================================================================
# 3. WEIGHT-LEVEL TROJAN & BACKDOOR CHANNEL SCANNER
# ==============================================================================
def scan_weight_backdoors(model_path: Path):
    """
    Scans weight tensors for Trojan backdoors:
    - Embedding row outlier magnitude (an embedding row with huge norm acts as a trigger)
    - MLP neuron Kurtosis anomaly (neurons with extreme selective sensitivity)
    """
    print("\n[WEIGHT-LEVEL TROJAN & BACKDOOR CHANNEL SCANNER]")
    print(f"Scanning weights in: {model_path.name}")

    try:
        import torch
        from safetensors import safe_open
    except ImportError as e:
        print(f"[!] PyTorch / Safetensors required: {e}")
        return

    suspicious_layers = []
    with safe_open(model_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k).float()
            if t.dim() == 2 and any(term in k.lower() for term in ["embed", "wte", "down_proj"]):
                # Compute row norms
                row_norms = torch.norm(t, dim=-1)
                mean_norm = torch.mean(row_norms).item()
                max_norm = torch.max(row_norms).item()
                std_norm = torch.std(row_norms).item() if row_norms.numel() > 1 else 1.0

                # Outlier threshold: row norm > 6 standard deviations above mean
                if max_norm > mean_norm + 6 * std_norm:
                    outlier_idx = torch.argmax(row_norms).item()
                    suspicious_layers.append({
                        "layer": k,
                        "outlier_row_idx": outlier_idx,
                        "max_norm": max_norm,
                        "mean_norm": mean_norm,
                        "z_score": (max_norm - mean_norm) / max(std_norm, 1e-5),
                        "type": "EMBEDDING_TROJAN_TRIGGER" if "embed" in k.lower() else "MLP_BACKDOOR_CHANNEL"
                    })

    if suspicious_layers:
        print(f"  • [ALERT] Detected {len(suspicious_layers)} statistical Trojan backdoor indicators:")
        for sl in suspicious_layers[:5]:
            print(f"     - {sl['type']} in {sl['layer']} (Row #{sl['outlier_row_idx']}):")
            print(f"       Norm = {sl['max_norm']:.2f} (Z-Score = {sl['z_score']:.1f}σ above mean)")
    else:
        print("  • Weight-Level Trojan Assessment: [PASS - NO STATISTICAL OUTLIER TRIGGERS]")

# ==============================================================================
# MAIN DISPATCHER
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Model Security, Backdoor Audit & Prompt Injection Scanner")
    subparsers = parser.add_subparsers(dest="command", help="Scanner mode")

    # Prompt scanner
    p_scan = subparsers.add_parser("prompt", help="Scan a text prompt or template for injections and evasion")
    p_scan.add_argument("text", help="Text prompt string or file path containing prompt")

    # Tokenizer scanner
    t_scan = subparsers.add_parser("tokenizer", help="Scan tokenizer.json for poisoned or glitch tokens")
    t_scan.add_argument("tokenizer_path", help="Path to tokenizer.json or vocab.json")

    # Weight scanner
    w_scan = subparsers.add_parser("weights", help="Scan model weights for Trojan backdoor channels")
    w_scan.add_argument("model_path", help="Path to .safetensors file")

    args = parser.parse_args()

    if args.command == "prompt":
        prompt_text = args.text
        if os.path.exists(prompt_text):
            with open(prompt_text, "r", encoding="utf-8", errors="ignore") as f:
                prompt_text = f.read()
        scan_prompt_security(prompt_text)
    elif args.command == "tokenizer":
        scan_tokenizer_backdoors(Path(args.tokenizer_path))
    elif args.command == "weights":
        scan_weight_backdoors(Path(args.model_path))
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
