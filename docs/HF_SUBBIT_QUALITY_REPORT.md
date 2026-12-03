# HF Sub-Bit & Polytope Prompt Quality Report (`gpt2`)

## Mode: `e8_1bpw_ldlq` (avg cos_sim=0.9999, top1_match=40.0%)

| Prompt | Cos Sim | Top-1 Match | Quantized Output |
|---|---:|---:|---|
| `The capital of France is` | 0.9999 | 1 | `The capital of France is the city of the city of the city of the most most` |
| `In quantum mechanics, the wave function` | 0.9999 | 1 | `In quantum mechanics, the wave function is a fundamental to the fundamental, but` |
| `def fibonacci(n):` | 0.9997 | 0 | `def fibonacci(n): 1.1.1.1.1. (1` |
| `Explain why the sky is blue:` | 0.9999 | 0 | `Explain why the sky is blue: the most expensive is a few, and the most expensive` |
| `2 + 2 * 3 =` | 0.9999 | 0 | `2 + 2 * 3 = 1.1% 2.1% 2.1%` |

## Mode: `leech24_incoherent` (avg cos_sim=1.0000, top1_match=80.0%)

| Prompt | Cos Sim | Top-1 Match | Quantized Output |
|---|---:|---:|---|
| `The capital of France is` | 1.0000 | 1 | `The capital of France is the capital of France. It is the capital of France.` |
| `In quantum mechanics, the wave function` | 1.0000 | 1 | `In quantum mechanics, the wave function is a function of the wave function. The ` |
| `def fibonacci(n):` | 1.0000 | 1 | `def fibonacci(n):  for n in range(n):  if` |
| `Explain why the sky is blue:` | 1.0000 | 1 | `Explain why the sky is blue:  The sky is blue.  The sky is` |
| `2 + 2 * 3 =` | 1.0000 | 0 | `2 + 2 * 3 = 4.5  The first two numbers are the number` |
