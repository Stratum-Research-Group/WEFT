#!/usr/bin/env python3
"""
scripts/check_lean_axioms.py
Compile Lean 4 files and verify via `#print axioms` that every `theorem`/`lemma`
depends ONLY on standard Lean foundations: {propext, Classical.choice, Quot.sound}.
Rejects `sorryAx`, warnings about `declaration uses 'sorry'`, and any custom axiom.
Supports parallel execution via `--jobs N`.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def strip_comments_preserve_lines(text: str) -> str:
    """Replace comments with spaces/newlines while keeping line alignment intact."""
    out = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        if depth == 0 and text[i : i + 2] == "/-":
            depth = 1
            out.append("  ")
            i += 2
        elif depth > 0 and text[i : i + 2] == "/-":
            depth += 1
            out.append("  ")
            i += 2
        elif depth > 0 and text[i : i + 2] == "-/":
            depth -= 1
            out.append("  ")
            i += 2
        elif depth > 0:
            out.append("\n" if text[i] == "\n" else " ")
            i += 1
        elif text[i : i + 2] == "--":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def extract_declarations(code: str) -> list[str]:
    """Extract fully-qualified theorem/lemma names by tracking namespace/section scopes."""
    decls: list[str] = []
    # Track stack of (kind, segments_pushed)
    scope_stack: list[tuple[str, list[str]]] = []
    for raw_line in code.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.']+)", line)
        if m_ns:
            segs = m_ns.group(1).split(".")
            scope_stack.append(("namespace", segs))
            continue
        m_sec = re.match(r"^section(?:\s+([A-Za-z0-9_.']+))?", line)
        if m_sec:
            scope_stack.append(("section", []))
            continue
        m_end = re.match(r"^end(?:\s+([A-Za-z0-9_.']+))?", line)
        if m_end and scope_stack:
            scope_stack.pop()
            continue
        m_thm = re.match(r"^(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)", line)
        if m_thm:
            prefix_segs = []
            for kind, segs in scope_stack:
                if kind == "namespace":
                    prefix_segs.extend(segs)
            name = m_thm.group(1)
            qual = ".".join(prefix_segs + [name]) if prefix_segs else name
            decls.append(qual)
    return decls


def check_file(path_str: str) -> tuple[bool, str]:
    p = Path(path_str)
    if not p.exists():
        return False, f"FAIL(missing) {path_str}"
    src = p.read_text(encoding="utf-8")
    code = strip_comments_preserve_lines(src)

    if re.search(r"\bsorry\b", code):
        return False, f"FAIL(sorry) {path_str}: active code contains 'sorry'"
    if re.search(r"^\s*axiom\s+\w+", code, re.MULTILINE):
        return False, f"FAIL(axiom) {path_str}: active code declares custom 'axiom'"

    decls = extract_declarations(code)
    needs_mathlib = bool(re.search(r"^\s*import\s+Mathlib\b", code, re.MULTILINE))
    cmd = ["lake", "env", "lean"] if needs_mathlib else ["lean"]

    # If namespaces were left open at EOF, check `#print axioms` inside an `end` or adjust:
    # Actually extract_declarations records full path, which works when namespaces are closed,
    # OR if a namespace is unclosed, we should not prepend it twice. Let's inspect open tail stack cleanly:
    open_segs: list[str] = []
    tail_stack: list[tuple[str, list[str]]] = []
    for raw_line in code.splitlines():
        line = raw_line.strip()
        if m_ns := re.match(r"^namespace\s+([A-Za-z0-9_.']+)", line):
            tail_stack.append(("namespace", m_ns.group(1).split(".")))
        elif re.match(r"^section\b", line):
            tail_stack.append(("section", []))
        elif re.match(r"^end\b", line) and tail_stack:
            tail_stack.pop()
    for kind, segs in tail_stack:
        if kind == "namespace":
            open_segs.extend(segs)
    open_prefix = (".".join(open_segs) + ".") if open_segs else ""

    prints = []
    for d in decls:
        if open_prefix and d.startswith(open_prefix):
            prints.append(f"#print axioms {d[len(open_prefix):]}")
        else:
            prints.append(f"#print axioms {d}")

    probe = src + ("\n\n" + "\n".join(prints) + "\n" if prints else "\n")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as t:
            t.write(probe)
            tmp_path = t.name
        r = subprocess.run(cmd + [tmp_path], capture_output=True, text=True)
        out = r.stdout + "\n" + r.stderr
        if r.returncode != 0:
            return False, f"FAIL(compile) {path_str}\n{out[:800]}"
        if "declaration uses 'sorry'" in out or "declaration uses `sorry`" in out or "sorryAx" in out:
            return False, f"FAIL(sorryAx) {path_str}\n{out[:500]}"
        used: set[str] = set()
        for m in re.finditer(r"depends on axioms:\s*\[([^\]]*)\]", out):
            used |= {a.strip() for a in m.group(1).split(",") if a.strip()}
        extra = used - ALLOWED
        if extra:
            return False, f"FAIL(axioms) {path_str}: unauthorized axioms {sorted(extra)}"
        return True, f"OK {path_str}: {len(decls)} decls, axioms <= std ({sorted(used)})"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Lean 4 files with `#print axioms`.")
    parser.add_argument("files", nargs="+", help="Lean files to audit")
    parser.add_argument("--jobs", "-j", type=int, default=min(os.cpu_count() or 4, 8), help="Parallel workers")
    args = parser.parse_args()

    results: dict[str, tuple[bool, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {pool.submit(check_file, f): f for f in args.files}
        for fut in as_completed(futs):
            f = futs[fut]
            results[f] = fut.result()

    bad = 0
    for f in args.files:
        ok, msg = results[f]
        print(msg)
        if not ok:
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
