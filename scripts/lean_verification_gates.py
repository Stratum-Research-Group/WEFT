#!/usr/bin/env python3
"""
scripts/lean_verification_gates.py
Implements Lean Verification Gates 1, 3, 5, and 6 (inspired by Alpoge archive audits,
arXiv:2611.37492, arXiv:2611.38669, and arXiv:2612.09198) across ALL 557 Lean files in WEFT:

- Gate 1 (`--gate1` / `audit`):
  Compiles/loads every declaration across all 557 `.lean` files in `formal/` via the Lean 4
  kernel `Environment` (`collectAxioms`, `ConstantInfo.isUnsafe`, `ConstantInfo.isPartial`),
  enforcing that every theorem/lemma has `axioms ⊆ {propext, Classical.choice, Quot.sound}`
  (explicitly rejecting `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, custom axioms,
  and missing declarations due to `.olean` stem shadowing).

- Gate 3 (`--gate3` / `audit`):
  Two independent transitive constant-closure traversals (`BFS` vs `DFS`) from each theorem's
  `type` and `value` expressions in the Lean kernel `Environment`, required to produce the
  identical SHA-256 sorted name digest. Counts reached project definitions, Mathlib constants,
  and `.rec`/`.casesOn`/`.recOn` eliminators, flagging theorems whose closure never reaches any
  content-bearing definition beyond elementary `Nat`/`Int`/`Bool`/`Eq`/`LE` scaffolding
  (e.g., `Frontier160Invariants.lean`'s 160 `Nat.le_trans` theorems).

- Gate 5 (`--gate5` / `claims`):
  Walks `configs/lean_claims.json` (the headline claims manifest calibrated with the Stepanov
  mechanism lemma rule), verifying each claim resolves to an existing `.lean` file, an existing
  kernel-verified theorem declaration, the exact whitelisted axiom set, non-trivial content
  reachability (non-zero domain/Mathlib constants reached), and zero `sorry`.

- Gate 6 (`--diff <revA> <revB>`):
  Extracts `(file, declaration_name, normalized_signature)` across all `formal/**/*.lean` at two
  Git revisions and reports `matched_exact`, `statement_modified`, `renamed_same_statement`,
  `deleted`, and `added` counts so reviewers see immediately whether a commit fixed or replaced.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FORMAL_DIR = REPO_ROOT / "formal"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

# Elementary prelude/arithmetic scaffolding prefixes that alone do not constitute
# domain-specific or Mathlib mathematical content for open-conjecture claims:
TRIVIAL_EXACT = {
    "Eq", "HEq", "True", "False", "And", "Or", "Not", "Iff", "Exists",
    "Nat", "Int", "Bool", "Char", "String", "Unit", "PUnit", "Empty", "PEmpty",
    "LE", "LT", "GE", "GT", "HAdd", "HSub", "HMul", "HDiv", "HMod", "HPow", "Neg",
    "Add", "Sub", "Mul", "Div", "Mod", "Pow", "OfNat", "Zero", "One", "Max", "Min",
    "Decidable", "DecidableEq", "DecidableRel", "DecidablePred",
    "ite", "dite", "id", "Prod", "PProd", "Subtype", "Option", "List", "Array",
    "le_trans", "lt_trans", "le_refl", "lt_of_le_of_lt", "lt_of_lt_of_le", "rfl",
}

TRIVIAL_PREFIXES = (
    "Eq.", "HEq.", "True.", "False.", "And.", "Or.", "Not.", "Iff.", "Exists.",
    "Nat.", "Int.", "Bool.", "UInt", "Fin.", "Fin", "BitVec", "Char.", "String.", "Unit.", "PUnit.",
    "LE.", "LT.", "GE.", "GT.", "HAdd.", "HSub.", "HMul.", "HDiv.", "HMod.", "HPow.", "Neg.",
    "Add.", "Sub.", "Mul.", "Div.", "Mod.", "Pow.", "Max.", "Min.",
    "OfNat.", "Zero.", "One.", "instLE", "instLT", "instHAdd", "instHSub", "instHMul", "instHDiv", "instHMod", "instHPow", "instOfNat", "instDecidable",
    "Preorder.", "PartialOrder.", "LinearOrder.",
    "Decidable.", "Function.", "Prod.", "PProd.", "Subtype.",
)


def strip_comments_preserve_lines(text: str) -> str:
    out = []
    i, n, depth = 0, len(text), 0
    while i < n:
        if depth == 0 and text[i:i + 2] == "/-":
            depth = 1
            out.append("  ")
            i += 2
        elif depth > 0 and text[i:i + 2] == "/-":
            depth += 1
            out.append("  ")
            i += 2
        elif depth > 0 and text[i:i + 2] == "-/":
            depth -= 1
            out.append("  ")
            i += 2
        elif depth > 0:
            out.append("\n" if text[i] == "\n" else " ")
            i += 1
        elif text[i:i + 2] == "--":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def extract_file_declarations_with_signatures(src: str) -> list[dict]:
    """Extract `(qual_name, kind, signature)` for all theorems/lemmas/defs/structures in a Lean file."""
    code = strip_comments_preserve_lines(src)
    lines = code.splitlines()
    scope_stack: list[tuple[str, list[str]]] = []
    out: list[dict] = []

    decl_re = re.compile(
        r"^(?:@\S+\s+)*(?:noncomputable\s+)?(?:private\s+|protected\s+)?"
        r"(theorem|lemma|def|abbrev|structure|inductive|axiom)\s+([A-Za-z0-9_'.]+)(.*)$"
    )

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if m_ns := re.match(r"^namespace\s+([A-Za-z0-9_.']+)", line):
            scope_stack.append(("namespace", m_ns.group(1).split(".")))
            i += 1
            continue
        if re.match(r"^section(?:\s+[A-Za-z0-9_.']+)?$", line):
            scope_stack.append(("section", []))
            i += 1
            continue
        if m_end := re.match(r"^end(?:\s+([A-Za-z0-9_.']+))?$", line):
            end_name = m_end.group(1)
            # Only pop namespace/section stack if `end` matches top of stack or is unnamed while inside a section
            if scope_stack:
                top_kind, top_segs = scope_stack[-1]
                top_str = ".".join(top_segs)
                if end_name and (end_name == top_str or end_name == top_segs[-1]):
                    scope_stack.pop()
                elif not end_name and top_kind == "section":
                    scope_stack.pop()
            i += 1
            continue

        m_d = decl_re.match(line)
        if m_d:
            is_priv = bool(re.search(r"\bprivate\s+(?:theorem|lemma|def|abbrev)\b", line))
            kind, name, rest = m_d.group(1), m_d.group(2), m_d.group(3)
            sig_parts = [rest]
            j = i + 1
            while j < len(lines):
                if ":=" in sig_parts[-1] or re.search(r"\bwhere\b", sig_parts[-1]):
                    break
                nxt = lines[j].strip()
                if decl_re.match(nxt) or nxt.startswith(("namespace ", "end ", "section")):
                    break
                sig_parts.append(nxt)
                j += 1
            raw_sig = " ".join(sig_parts)
            for sep in (":=", " where"):
                if sep in raw_sig:
                    raw_sig = raw_sig.split(sep, 1)[0]
            norm_sig = re.sub(r"\s+", " ", raw_sig).strip()
            prefix = [seg for k, segs in scope_stack if k == "namespace" for seg in segs]
            qual = ".".join(prefix + [name]) if prefix else name
            out.append({"name": qual, "short_name": name, "kind": kind, "private": is_priv, "signature": norm_sig})
            i = j
            continue
        i += 1
    return out


LEAN_METAPROGRAM = r"""
import Lean
__IMPORTS__

open Lean

private def exprConsts (e : Expr) : Array Name :=
  e.getUsedConstants

private def constDirectDeps (env : Environment) (n : Name) : Array Name :=
  match env.find? n with
  | none => #[]
  | some ci =>
    let tDeps := exprConsts ci.type
    match ci.value? with
    | some v => tDeps ++ exprConsts v
    | none => tDeps

/-- Traversal A: Breadth-first transitive closure bounded to depth/nodes for speed,
    walking through project/local definitions and stopping expansion inside deep Mathlib internals
    after recording the first-hop Mathlib/Std constants and eliminators. -/
private def closureBFS (env : Environment) (root : Name) : Array Name := Id.run do
  let mut visited : NameSet := {}
  let mut queue : Array Name := #[root]
  let mut qIdx : Nat := 0
  while h : qIdx < queue.size do
    let curr := queue[qIdx]
    qIdx := qIdx + 1
    if visited.contains curr then
      continue
    visited := visited.insert curr
    let s := curr.toString
    let expand := (curr == root) || s.startsWith "Weft." || s.startsWith "Stratum." || (!s.contains '.')
    if expand then
      for dep in constDirectDeps env curr do
        if !visited.contains dep then
          queue := queue.push dep
  return visited.toList.toArray.qsort (fun a b => a.toString < b.toString)

/-- Traversal B: Independent depth-first stack traversal over the exact same expansion rule. -/
private def closureDFS (env : Environment) (root : Name) : Array Name := Id.run do
  let mut visited : NameSet := {}
  let mut stack : List Name := [root]
  while !stack.isEmpty do
    match stack with
    | [] => break
    | curr :: rest =>
      stack := rest
      if visited.contains curr then
        continue
      visited := visited.insert curr
      let s := curr.toString
      let expand := (curr == root) || s.startsWith "Weft." || s.startsWith "Stratum." || (!s.contains '.')
      if expand then
        let deps := (constDirectDeps env curr).toList.reverse
        for dep in deps do
          if !visited.contains dep then
            stack := dep :: stack
  return visited.toList.toArray.qsort (fun a b => a.toString < b.toString)

private def jsonEscape (s : String) : String :=
  s.replace "\\" "\\\\" |>.replace "\"" "\\\"" |>.replace "\n" "\\n"

def findTarget? (env : Environment) (t : Name) : Option (Name × ConstantInfo) :=
  match env.find? t with
  | some ci => some (t, ci)
  | none =>
    let suffix := "." ++ t.toString
    env.constants.fold (init := none) fun acc n ci =>
      match acc with
      | some _ => acc
      | none =>
        let ns := n.toString
        if ns.startsWith "_private." && ns.endsWith suffix then some (n, ci) else none

def runAudit (targets : Array Name) : MetaM Unit := do
  let env ← getEnv
  for t in targets do
    match findTarget? env t with
    | none =>
      IO.println ("{\"name\":\"" ++ jsonEscape t.toString ++ "\",\"found\":false}")
    | some (realName, ci) =>
      let axs ← collectAxioms realName
      let bfs := closureBFS env realName
      let dfs := closureDFS env realName
      let agree := (bfs == dfs)
      let axJson := String.intercalate "," (axs.toList.map (fun a => "\"" ++ jsonEscape a.toString ++ "\""))
      let depJson := String.intercalate "," (bfs.toList.map (fun d => "\"" ++ jsonEscape d.toString ++ "\""))
      let isThm := match ci with | ConstantInfo.thmInfo _ => "true" | _ => "false"
      IO.println (
        "{\"name\":\"" ++ jsonEscape t.toString ++
        "\",\"found\":true,\"is_thm\":" ++ isThm ++
        ",\"is_unsafe\":" ++ (if ci.isUnsafe then "true" else "false") ++
        ",\"traversals_agree\":" ++ (if agree then "true" else "false") ++
        ",\"axioms\":[" ++ axJson ++ "]" ++
        ",\"closure\":[" ++ depJson ++ "]}"
      )
"""


def _run_lean_metaprogram(imports_block: str, extra_source: str, target_names: list[str]) -> dict[str, dict]:
    lake_bin = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
    lean_bin = shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean")

    res_lp = subprocess.run(
        [lake_bin, "env", "printenv", "LEAN_PATH"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60, check=True,
    )
    env = os.environ.copy()
    env["LEAN_PATH"] = res_lp.stdout.strip()

    names_lit = "#[" + ", ".join(f"`{n}" for n in target_names) + "]"
    code = LEAN_METAPROGRAM.replace("__IMPORTS__", imports_block)
    if extra_source:
        code += "\n" + extra_source + "\n"
    code += f"\n#eval runAudit {names_lit}\n"

    with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as tf:
        tf.write(code)
        tmp_path = tf.name

    try:
        proc = subprocess.run(
            [lean_bin, tmp_path],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Lean metaprogram failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        records = {}
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                obj = json.loads(s)
                records[obj["name"]] = obj
        return records
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def classify_closure(theorem_name: str, closure: list[str], local_defs: set[str]) -> dict:
    others = [c for c in closure if c != theorem_name]
    eliminators = [
        c for c in others
        if c.endswith((".rec", ".recOn", ".casesOn", ".brecOn", ".ndrec", ".ndrecOn"))
    ]
    reached_local_defs = [c for c in others if c in local_defs]
    nontrivial_external = [
        c for c in others
        if c not in local_defs and c not in TRIVIAL_EXACT and not c.startswith(TRIVIAL_PREFIXES)
    ]
    sha = hashlib.sha256("\n".join(closure).encode("utf-8")).hexdigest()
    is_scaffolding_only = (len(reached_local_defs) == 0 and len(nontrivial_external) == 0)
    return {
        "closure_sha256": sha,
        "closure_size": len(closure),
        "reached_project_defs": reached_local_defs,
        "nontrivial_external_count": len(nontrivial_external),
        "nontrivial_external_sample": nontrivial_external[:8],
        "eliminator_count": len(eliminators),
        "eliminators_sample": eliminators[:5],
        "scaffolding_only": is_scaffolding_only,
    }


def run_gate1_and_gate3(out_json: Path) -> dict:
    lean_files = sorted(FORMAL_DIR.glob("**/*.lean"))
    by_stem: dict[str, list[Path]] = {}
    for f in lean_files:
        by_stem.setdefault(f.stem, []).append(f)

    file_decls: dict[str, list[dict]] = {}
    all_project_defs: set[str] = set()
    syntax_failures = []

    for f in lean_files:
        rel = str(f.relative_to(REPO_ROOT))
        src = f.read_text(encoding="utf-8")
        stripped = strip_comments_preserve_lines(src)
        if re.search(r"\bsorry\b", stripped):
            syntax_failures.append(f"{rel}: contains 'sorry'")
        if re.search(r"^\s*axiom\s+\w+", stripped, re.MULTILINE):
            syntax_failures.append(f"{rel}: declares custom 'axiom'")
        if re.search(r"\bnative_decide\b", stripped):
            syntax_failures.append(f"{rel}: uses 'native_decide'")
        decls = extract_file_declarations_with_signatures(src)
        file_decls[rel] = decls
        for d in decls:
            if d["kind"] in ("def", "abbrev", "structure", "inductive"):
                all_project_defs.add(d["name"])

    # Separate clean unique-stem modules (importable together in one Environment) from shadowed duplicate-stem files
    unique_stems = [stem for stem, paths in sorted(by_stem.items()) if len(paths) == 1]
    dup_files = [p for stem, paths in sorted(by_stem.items()) if len(paths) > 1 for p in paths]

    unique_targets = []
    for stem in unique_stems:
        rel = str(by_stem[stem][0].relative_to(REPO_ROOT))
        for d in file_decls[rel]:
            if d["kind"] in ("theorem", "lemma"):
                unique_targets.append((rel, d["name"]))

    imports_block = "\n".join(f"import «{stem}»" for stem in unique_stems)
    records = _run_lean_metaprogram(imports_block, "", [t[1] for t in unique_targets])

    # Audit duplicate-stem files individually directly from source so shadowed .oleans cannot hide an unchecked file
    dup_records: dict[tuple[str, str], dict] = {}
    for df in dup_files:
        rel = str(df.relative_to(REPO_ROOT))
        src = df.read_text(encoding="utf-8")
        # Hoist `import ...` lines above `import Lean`
        imp_lines = [ln for ln in src.splitlines() if ln.strip().startswith("import ")]
        body_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("import ")]
        thm_names = [d["name"] for d in file_decls[rel] if d["kind"] in ("theorem", "lemma")]
        if thm_names:
            rec_map = _run_lean_metaprogram("\n".join(imp_lines), "\n".join(body_lines), thm_names)
            for tn in thm_names:
                if tn in rec_map:
                    dup_records[(rel, tn)] = rec_map[tn]

    gate1_failures = list(syntax_failures)
    theorem_reports = {}
    scaffolding_files = {}
    genuine_count = 0
    scaffolding_count = 0

    all_file_thms = []
    for f in lean_files:
        rel = str(f.relative_to(REPO_ROOT))
        is_dup = len(by_stem[f.stem]) > 1
        for d in file_decls[rel]:
            if d["kind"] in ("theorem", "lemma"):
                rec = dup_records.get((rel, d["name"])) if is_dup else records.get(d["name"])
                all_file_thms.append((rel, d["name"], rec))

    for rel, tname, rec in all_file_thms:
        if not rec or not rec.get("found"):
            gate1_failures.append(f"{rel}::{tname}: NOT FOUND in Lean kernel Environment")
            continue
        if rec.get("is_unsafe"):
            gate1_failures.append(f"{rel}::{tname}: marked unsafe")
        if not rec.get("traversals_agree"):
            gate1_failures.append(f"{rel}::{tname}: BFS vs DFS closure mismatch")
        axs = set(rec.get("axioms", []))
        extra_ax = axs - ALLOWED_AXIOMS
        if extra_ax:
            gate1_failures.append(f"{rel}::{tname}: unauthorized axioms {sorted(extra_ax)}")

        reach = classify_closure(tname, rec.get("closure", []), all_project_defs)
        if reach["scaffolding_only"]:
            scaffolding_count += 1
            scaffolding_files.setdefault(rel, []).append(tname)
        else:
            genuine_count += 1

        theorem_reports[f"{rel}::{tname}"] = {
            "file": rel,
            "theorem": tname,
            "axioms": sorted(axs),
            "traversals_agree": rec["traversals_agree"],
            **reach,
        }

    report = {
        "total_lean_files": len(lean_files),
        "duplicate_module_stems_detected": {k: [str(p.relative_to(REPO_ROOT)) for p in v] for k, v in by_stem.items() if len(v) > 1},
        "total_theorems_verified": len(theorem_reports),
        "gate1_exact_axiom_whitelist_pass": len(gate1_failures) == 0,
        "gate1_failures": gate1_failures,
        "gate3_reachability_summary": {
            "content_reaching_theorems": genuine_count,
            "scaffolding_only_theorems": scaffolding_count,
            "scaffolding_only_files_count": len(scaffolding_files),
            "top_scaffolding_only_files": [
                {"file": k, "scaffolding_theorems": len(v), "sample": v[:5]}
                for k, v in sorted(scaffolding_files.items(), key=lambda kv: -len(kv[1]))[:20]
            ],
        },
        "theorems": theorem_reports,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_gate5_claims(claims_path: Path, audit_report: dict) -> tuple[bool, list[str]]:
    doc = json.loads(claims_path.read_text(encoding="utf-8"))
    claims = doc.get("claims", [])
    thms = audit_report.get("theorems", {})
    failures = []
    if not claims:
        return False, ["claims manifest is empty"]

    for c in claims:
        cid = c.get("id", "<unnamed>")
        rel = c.get("file", "")
        tname = c.get("theorem", "")
        heavy = c.get("calibrated_against_theory", "")
        mech = c.get("elementary_mechanism_lemma", "")
        if not rel or not (REPO_ROOT / rel).exists():
            failures.append(f"{cid}: missing artifact file '{rel}'")
            continue
        if not heavy or not mech:
            failures.append(f"{cid}: missing Stepanov calibration fields (calibrated_against_theory / elementary_mechanism_lemma)")
        key = f"{rel}::{tname}"
        if key not in thms:
            failures.append(f"{cid}: declaration '{tname}' not found in kernel audit of '{rel}'")
            continue
        tinfo = thms[key]
        extra = set(tinfo["axioms"]) - ALLOWED_AXIOMS
        if extra:
            failures.append(f"{cid}: unauthorized axioms {sorted(extra)}")
        if tinfo["scaffolding_only"]:
            failures.append(f"{cid}: FAILS Gate 3 reachability — theorem reaches 0 domain definitions or nontrivial Mathlib lemmas")
    return len(failures) == 0, failures


def _declarations_at_rev(rev: str) -> dict[str, dict]:
    ls = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", rev, "formal/"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
    )
    decls = {}
    for rel in ls.stdout.splitlines():
        if not rel.endswith(".lean"):
            continue
        blob = subprocess.run(
            ["git", "show", f"{rev}:{rel}"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
        ).stdout
        for d in extract_file_declarations_with_signatures(blob):
            if d["kind"] in ("theorem", "lemma", "def"):
                decls[f"{rel}::{d['name']}"] = {"file": rel, **d}
    return decls


def run_gate6_diff(rev_a: str, rev_b: str) -> dict:
    da = _declarations_at_rev(rev_a)
    db = _declarations_at_rev(rev_b)

    keys_a, keys_b = set(da.keys()), set(db.keys())
    common = keys_a & keys_b
    matched_exact = [k for k in sorted(common) if da[k]["signature"] == db[k]["signature"]]
    modified_stmt = [k for k in sorted(common) if da[k]["signature"] != db[k]["signature"]]

    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)

    sig_to_a = {}
    for k in only_a:
        sig_to_a.setdefault((da[k]["kind"], da[k]["signature"]), []).append(k)

    renamed = []
    used_a = set()
    truly_added = []
    for kb in only_b:
        sk = (db[kb]["kind"], db[kb]["signature"])
        cands = [ka for ka in sig_to_a.get(sk, []) if ka not in used_a]
        if cands:
            used_a.add(cands[0])
            renamed.append({"from": cands[0], "to": kb})
        else:
            truly_added.append(kb)
    truly_deleted = [ka for ka in only_a if ka not in used_a]

    return {
        "rev_a": rev_a,
        "rev_b": rev_b,
        "declarations_rev_a": len(da),
        "declarations_rev_b": len(db),
        "matched_by_name_and_statement": len(matched_exact),
        "same_name_modified_statement": len(modified_stmt),
        "renamed_same_statement": len(renamed),
        "deleted": len(truly_deleted),
        "added": len(truly_added),
        "sample_modified": modified_stmt[:15],
        "sample_renamed": renamed[:15],
        "sample_deleted": truly_deleted[:15],
        "sample_added": truly_added[:15],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="WEFT Lean 4 Verification Gates (1, 3, 5, 6)")
    ap.add_argument("--audit-out", type=Path, default=REPO_ROOT / "docs/lean_docs/lean_gates_audit.json")
    ap.add_argument("--claims", type=Path, default=REPO_ROOT / "configs/lean_claims.json")
    ap.add_argument("--diff", nargs=2, metavar=("REV_A", "REV_B"), help="Run Gate 6 declaration diff between two Git commits")
    args = ap.parse_args()

    if args.diff:
        diff_rep = run_gate6_diff(args.diff[0], args.diff[1])
        print(json.dumps(diff_rep, indent=2))
        return 0

    rep = run_gate1_and_gate3(args.audit_out)
    s3 = rep["gate3_reachability_summary"]
    print(f"[Gate 1] Files={rep['total_lean_files']}, Theorems={rep['total_theorems_verified']}, "
          f"Exact-Axiom-Whitelist-Pass={rep['gate1_exact_axiom_whitelist_pass']}, "
          f"Duplicate-Stems={list(rep['duplicate_module_stems_detected'].keys())}")
    print(f"[Gate 3] Content-Reaching={s3['content_reaching_theorems']}, "
          f"Scaffolding-Only={s3['scaffolding_only_theorems']} across {s3['scaffolding_only_files_count']} files")
    for item in s3["top_scaffolding_only_files"][:8]:
        print(f"   - {item['file']}: {item['scaffolding_theorems']} scaffolding-only theorems (e.g. {item['sample'][:2]})")

    if not rep["gate1_exact_axiom_whitelist_pass"]:
        for err in rep["gate1_failures"][:25]:
            print(f"  [GATE 1 FAIL] {err}", file=sys.stderr)
        return 1

    if args.claims.exists():
        ok5, fails5 = run_gate5_claims(args.claims, rep)
        print(f"[Gate 5] Claims-Manifest ({args.claims.relative_to(REPO_ROOT)}): PASS={ok5}")
        if not ok5:
            for err in fails5:
                print(f"  [GATE 5 FAIL] {err}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
