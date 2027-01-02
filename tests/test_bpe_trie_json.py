import json
import shutil
import subprocess
import textwrap
import pytest

tokenizers = pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


CPP_TOK_TEST = textwrap.dedent(r'''
    #include "csrc/include/bpe_trie.h"
    #include <cstdio>
    #include <string>

    int main(int argc, char** argv) {
        if (argc < 3) return 2;
        std::string mode = argv[1];
        if (mode == "strict_fail") {
            try {
                auto tok = weft::BPETrieTokenizer::from_json_strict(argv[2]);
                return 1; // should have thrown
            } catch (const std::exception&) {
                return 0;
            }
        }
        auto tok = weft::BPETrieTokenizer::from_json_strict(argv[2]);
        std::string input = argv[3];
        auto ids = tok.encode(input);
        for (size_t i = 0; i < ids.size(); ++i) {
            std::printf("%d%s", ids[i], (i + 1 == ids.size()) ? "\n" : ",");
        }
        std::string decoded = tok.decode(ids);
        std::printf("DEC:%s\n", decoded.c_str());
        return 0;
    }
''')


def test_bpe_trie_loads_hf_tokenizer_json_and_fails_loud(tmp_path):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    # Train real byte-level BPE tokenizer via HuggingFace tokenizers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=350, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    corpus = [
        "hello world of geometric polytopes",
        "quantization in high dimensions",
        "magnetic field ring null point",
    ] * 10
    tok.train_from_iterator(corpus, trainer=trainer)
    tok_json = tmp_path / "tokenizer.json"
    tok.save(str(tok_json))

    src = tmp_path / "tok_test.cpp"
    src.write_text(CPP_TOK_TEST)
    exe = tmp_path / "tok_test"
    r = subprocess.run([gxx, "-std=c++20", "-O2", "-I.", str(src), "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    # 1. Fail-loud Gate G6 checks
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt")
    assert subprocess.run([str(exe), "strict_fail", str(tmp_path / "missing.json")]).returncode == 0
    assert subprocess.run([str(exe), "strict_fail", str(bad_json)]).returncode == 0

    # 2. Exact token ID parity with HF tokenizer
    for s in ["hello world", "geometric polytopes", "magnetic field"]:
        py_ids = tok.encode(s).ids
        r_ok = subprocess.run([str(exe), "encode", str(tok_json), s], capture_output=True, text=True)
        assert r_ok.returncode == 0, r_ok.stderr
        lines = r_ok.stdout.strip().splitlines()
        cpp_ids = [int(x) for x in lines[0].split(",")]
        assert cpp_ids == py_ids, f"Parity mismatch on {s!r}: cpp={cpp_ids} vs py={py_ids}"
        assert lines[1] == f"DEC:{s}"
