# Volume XLIII, Chapter 2: `DeepSeek-R1-1.5B` `e8_ldlq` (`u4_scales`) and Multi-Threaded C++ Parity

## 1. `e8_ldlq` (`u4_scales=True`) vs. `u8_scales` and `leech24_incoherent` on `1.5B`
| Mode (`1` shell, `pack_int4=True`) | Size (MB) | Effective BPW | CUDA Load | Avg Cos Sim | Gen (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `e8_ldlq` (`u8_scales=True`) | `1153.74` | `6.01` | `29.44s` | `0.8841` | `0.89` |
| `e8_ldlq` (`u4_scales=True`) | `1082.14` | `4.76` | `29.72s` | `0.8846` | `0.80` |
| `leech24_incoherent` (`u8_scales=True`) | `1006.64` | `4.43` | `22.09s` | `0.4095` | `1.29` |

`u4_scales=True` reduced `e8_ldlq` by `1.25 BPW` (`71.6 MB`) with zero loss in cosine similarity (`0.8846` vs. `0.8841`) and preserved coherent English generation.

## 2. Multi-Threaded Packed C++ Runtime (`weft_container.h`)
Eliminating the $8\times$ `root_idx` $\to$ `q_int8` expansion in `rd_1bpw_shell` and parallelizing `E8Linear::gemv` across `std::thread` workers (passing explicit `tmp_ptr` / `xg_ptr` pointers rather than capturing `thread_local` vectors) achieved `34.46s` load and `0.80 tok/s` (`1248.26 ms/tok`) on `DeepSeek-R1-1.5B`.
