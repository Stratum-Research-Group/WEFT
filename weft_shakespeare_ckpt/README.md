# weft_shakespeare_ckpt — provenance and known defect

`model.safetensors` SHA256: `62c332d20949d6b738e018bfbac8421ad9fc9b56716219c5f134a4e4a3ba419b`

Trained by `examples/train_weft_demo.py` on TinyShakespeare: 4,050,624 parameters, 6 layers,
d=256, window=64, rank=16, 1,500 steps, batch 16, seq_len 128, vocab 65.

## Known defect: the global recurrent branch was never trained

This checkpoint is from the second demo run (2026-11-18), taken after the fused Triton forward
kernel was wired into `WeftAttention.forward`. At that point `fused_chunk_recurrent_forward_triton`
was not wrapped in an `autograd.Function`, so `proj_k`, `proj_v` and `decay_logits` on the global
recurrent path were detached and received no gradient. Only the local attention path and the MLP
were trained.

Evidence: the first run, on the pure PyTorch path, reached Val Loss 2.3018 / PPL 9.99 at step 1500.
This run reached Val Loss 2.5721 / PPL 13.09 at the same hyperparameters — worse, because half the
model was frozen at initialisation. Greedy generation from this checkpoint was also observed to
collapse to a repeated `o` (`o` at 19.15% probability from the `ROMEO:\n` prompt, from the training
session's log rather than a committed artifact), which is consistent with an untrained global
branch.

## What this means for numbers measured against this checkpoint

Any quality, quantisation or serving figure measured on this checkpoint describes this model, not a
trained WEFT. That includes the 3.93x INT8 compression ratio with cosine similarity 0.999955, and
the serving throughput numbers. The 204,849 tok/s training throughput figure from the same run is a
speed measurement of a run in which the global branch was not learning.

The Triton forward path was autograd-wrapped (`WeftRecurrentFunction`) in `weft/modeling_weft.py` in
7d677fa (2026-11-18 19:36 +0200), which lands after 92e9057, the commit that first carried this
checkpoint. The checkpoint blob was never regenerated: the file at HEAD is still the weights written
by the step-973 run, SHA256 `62c332d2...`, so the defect described above is present in what the repo
ships. To produce a correctly trained demo checkpoint, re-run `examples/train_weft_demo.py` on a
commit that includes that wiring.
