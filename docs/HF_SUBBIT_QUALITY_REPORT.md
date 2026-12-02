# HF Sub-Bit & Polytope Prompt Quality Report (`gpt2`)

## Mode: `e8_incoherent` (avg cos_sim=0.9999, top1_match=60.0%)

| Prompt | Cos Sim | Top-1 Match | Quantized Output |
|---|---:|---:|---|
| `The capital of France is` | 0.9999 | 1 | `The capital of France is the most important part of the continent.  The most` |
| `In quantum mechanics, the wave function` | 0.9999 | 0 | `In quantum mechanics, the wave function of the wave function of the wave functio` |
| `def fibonacci(n):` | 0.9999 | 0 | `def fibonacci(n): [1] [2] [3] [4]` |
| `Explain why the sky is blue:` | 1.0000 | 1 | `Explain why the sky is blue:  The sky is blue:  The sky is` |
| `2 + 2 * 3 =` | 0.9999 | 1 | `2 + 2 * 3 = 3 * 4 = 4 * 5 = 6 * 7 =` |

## Mode: `subbit` (avg cos_sim=0.9995, top1_match=0.0%)

| Prompt | Cos Sim | Top-1 Match | Quantized Output |
|---|---:|---:|---|
| `The capital of France is` | 0.9994 | 0 | `The capital of France is,,,,,,,,,,,,` |
| `In quantum mechanics, the wave function` | 0.9995 | 0 | `In quantum mechanics, the wave function,,,,,,,,,,,,` |
| `def fibonacci(n):` | 0.9995 | 0 | `def fibonacci(n):,,,,,,,,,,,,` |
| `Explain why the sky is blue:` | 0.9995 | 0 | `Explain why the sky is blue:,,,,,,,,,,,,` |
| `2 + 2 * 3 =` | 0.9995 | 0 | `2 + 2 * 3 =,,,,,,,,,,,,` |
