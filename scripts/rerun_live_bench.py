"""Re-run weft.eval_live_bench after the throughput fix (tokens actually generated).
Round-robin over models, N rounds, so cold-start/order effects are visible. Writes one JSON."""
import json, os, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from weft.eval_live_bench import benchmark_model_inference

MODELS = {
    "weft2_foundation_5k": "checkpoints/weft2_foundation_5k.weft",
    "weft2_sft_15k": "checkpoints/weft2_sft_15k.weft",
    "weft2_grpo_15k": "checkpoints/weft2_grpo_15k.weft",
    "weft2_tool_grpo": "checkpoints/weft2_tool_grpo.weft",
    "gemma-4-E4B-it-subbit": "/run/media/akarta/AI/models/gemma-4-E4B-it-subbit.weft",
}
ROUNDS, MAX_TOK = 3, 16
out = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
       "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()),
       "max_new_tokens": MAX_TOK, "rounds": ROUNDS, "runs": []}
for r in range(ROUNDS):
    for name, path in MODELS.items():
        with tempfile.TemporaryDirectory() as d:
            os.symlink(os.path.abspath(path), os.path.join(d, "model.weft"))
            try:
                res = benchmark_model_inference(d, max_new_tokens=MAX_TOK)
                res.pop("model_dir", None)
                res["all_layers_healthy"] = bool(res["all_layers_healthy"])
            except Exception as e:
                res = {"error": repr(e)}
        res.update(model=name, round=r)
        out["runs"].append(res)
        print(name, r, {k: res.get(k) for k in ("tokens_per_second", "generated_token_count", "error")}, flush=True)
os.makedirs("benchmarks/results/rerun_fixed_tps", exist_ok=True)
json.dump(out, open("benchmarks/results/rerun_fixed_tps/live_bench_rerun.json", "w"), indent=2)
