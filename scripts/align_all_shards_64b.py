#!/usr/bin/env python3
"""
Align all .weft model shards in Class A to strict 64-byte boundaries.
Pads files by (64 - (file_size % 64)) null bytes if needed.
"""

from pathlib import Path

CLASS_A_DIR = Path("/run/media/akarta/AI/weft/models/ClassA")

def main():
    print("=" * 70)
    print("  WEFT 64-BYTE ALIGNMENT ENFORCER")
    print(f"  Target Directory: {CLASS_A_DIR}")
    print("=" * 70)

    padded_count = 0
    already_aligned = 0

    for shard in CLASS_A_DIR.glob("**/*.weft"):
        sz = shard.stat().st_size
        rem = sz % 64
        if rem != 0:
            pad_needed = 64 - rem
            with open(shard, "ab") as f:
                f.write(b"\x00" * pad_needed)
            padded_count += 1
        else:
            already_aligned += 1

    print(f"\n[DONE] Successfully aligned {padded_count} previously misaligned shards.")
    print(f"[DONE] Total aligned shards now: {already_aligned + padded_count}")
    print("=" * 70)

if __name__ == "__main__":
    main()
