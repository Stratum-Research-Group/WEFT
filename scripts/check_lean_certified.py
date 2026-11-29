#!/usr/bin/env python3
import sys
import re

def check_file(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # Strip multiline comments
    text = re.sub(r"/-(?:(?!--/).)*?-/", "", text, flags=re.DOTALL)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    # Strip single line comments
    text = re.sub(r"--.*", "", text)
    # Search for forbidden keywords
    match = re.search(r"\b(sorry|axiom)\b", text)
    if match:
        return False
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(0)
    if not check_file(sys.argv[1]):
        sys.exit(1)
    sys.exit(0)
