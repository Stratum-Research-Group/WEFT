#!/usr/bin/env python3
"""Compares the C++ tokenizer (build/weft_tok) with the HuggingFace reference on a corpus.
Usage: python3 scripts/check_tokenizer_parity.py TOKENIZER_DIR [--bin build/weft_tok] [--corpus FILE]
TOKENIZER_DIR holds tokenizer.json (+ tokenizer_config.json). Checks encode, decode and chat rendering.
Build first: g++ -O2 -std=c++17 csrc/cli/weft_tok_cli.cpp -o build/weft_tok
"""
import argparse, json, subprocess, sys

CORPUS = ["Hello, world!", "  leading and trailing  ", "line1\nline2\r\n\r\n  indented\ttab", "It's we've I'LL don't",
          "Numbers 1234567 and 3.14159, 2026-12-01", "日本語のテキストとemoji 😀🎉 and café naïve", "def f(x):\n    return x**2  # comment\n",
          "<|endoftext|> special <|im_start|>user hi", "a" * 50, "   ", "\u00a0nbsp and \u2028 sep", "https://example.com/path?q=1&r=2",
          "MiXeD CaSe wORds, punctuation!!! ?!... ...", "tabs\t\tand   multiple    spaces\n\n\nand blank lines", "x", " ", "\n", "ΑΒΓ αβγ привет мир", "a\u0301 combining"]
CHATS = [[{"role": "user", "content": "Hi there"}],
         [{"role": "system", "content": " Be brief. "}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}],
         [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "What's 2+2?\n"}],
         [{"role": "user", "content": " Hi "}, {"role": "assistant", "content": " Hello! "}, {"role": "user", "content": "caf\u00e9\n\n  indented"}],
         [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]]


def run(binp, mode, tok, lines, extra=()):
    r = subprocess.run([binp, mode, tok, *extra], input="\n".join(json.dumps(x) for x in lines) + "\n", capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("FAIL: weft_tok " + mode + ": " + r.stderr.strip())
    return [json.loads(l) for l in r.stdout.split("\n") if l]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tok"); ap.add_argument("--bin", default="build/weft_tok"); ap.add_argument("--corpus")
    ns = ap.parse_args()
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(ns.tok)
    corpus = list(CORPUS)
    if ns.corpus:
        corpus += [l.rstrip("\n") for l in open(ns.corpus, encoding="utf-8") if l.strip()]
    bad = 0
    got = run(ns.bin, "encode", ns.tok, corpus)
    for c, o in zip(corpus, got):
        ref = hf.encode(c, add_special_tokens=True)
        if ref != o:
            bad += 1; print("ENCODE MISMATCH", repr(c)[:60], "ref", ref[:10], "cpp", o[:10])
    print(f"encode: {len(corpus) - bad}/{len(corpus)} match")
    ids = [hf.encode(c, add_special_tokens=False) for c in corpus]
    dec = run(ns.bin, "decode", ns.tok, ids); dbad = 0
    for c, i, d in zip(corpus, ids, dec):
        ref = hf.decode(i, skip_special_tokens=True)
        if ref != d:
            dbad += 1; print("DECODE MISMATCH", repr(c)[:60], repr(ref)[:60], repr(d)[:60])
    print(f"decode: {len(corpus) - dbad}/{len(corpus)} match"); bad += dbad
    cbad = 0
    if getattr(hf, "chat_template", None):
        outs = []
        for m in CHATS:
            try:
                ref = hf.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            except Exception as e:
                ref = None
            outs.append(ref)
        ok = [(m, r) for m, r in zip(CHATS, outs) if r is not None]
        got = run(ns.bin, "chat", ns.tok, [m for m, _ in ok])
        for (m, r), g in zip(ok, got):
            if r != g:
                cbad += 1; print("CHAT MISMATCH\n ref", repr(r), "\n cpp", repr(g))
        print(f"chat: {len(ok) - cbad}/{len(ok)} match (templates that HF rejects are skipped)"); bad += cbad
        # token ids of the rendered chat, as the server tokenizes it (encode without extra special tokens)
        ibad = 0; texts = [g for g in got]
        cids = run(ns.bin, "encode", ns.tok, texts, extra=("--no-special",))
        for (m, r), g, ci in zip(ok, got, cids):
            ref_ids = hf.apply_chat_template(m, tokenize=True, add_generation_prompt=True)
            ref_ids = ref_ids["input_ids"] if hasattr(ref_ids, "keys") else ref_ids
            if list(ref_ids) != ci:
                ibad += 1; print("CHAT IDS MISMATCH", repr(g)[:70], "ref", list(ref_ids)[:12], "cpp", ci[:12])
        print(f"chat ids: {len(ok) - ibad}/{len(ok)} match"); bad += ibad
    print("RESULT:", "FAIL" if bad else "PASS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
