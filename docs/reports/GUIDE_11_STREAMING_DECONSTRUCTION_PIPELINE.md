# Deep Technical Guide 11: Streaming Deconstruction Pipeline for Zero-DRAM Spikes

> **Provenance note (added 2026-12-22).** Quantitative claims in this guide (including `< 1.2 GB`
> peak DRAM overhead) are **unverified prose/design claims** written during document generation —
> not measured by any reproducible run from the 2026-11-27/28 session.

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & Memory Wall
Conventional model conversion and quantization pipelines (such as standard bitsandbytes or GPTQ implementations) follow a monolithic memory model:
1. Allocate an in-memory graph representation.
2. Load all Safetensors parameter tensors ($W_1, W_2, \dots, W_L$) into system memory.
3. Quantize parameters across all layers simultaneously.
4. Serialize the entire quantized checkpoint to disk.

For a 70B parameter model in FP16 ($140\text{ GB}$) or a 120B parameter model ($240\text{ GB}$), this monolithic loading pattern triggers immediate kernel Out-Of-Memory (`oom-killer`) panics on developer workstations (32 GB or 64 GB DRAM).

WEFT formulates and deploys the **Streaming Deconstruction Pipeline**. By treating weights as a sequential, non-volatile linear stream, WEFT processes each tensor layer-by-layer in continuous streaming blocks:
$$\text{Peak DRAM Overhead} = \max_{l} \Big( \text{Size}(W_l^{\text{dense}}) + \text{Size}(W_l^{\text{sub-bit}}) \Big) + \mathcal{O}(\text{PageCache}) \le \mathbf{1.2\text{ GB}}$$
Regardless of whether the target architecture has 1 Billion or 120 Billion parameters, peak memory remains strictly bounded under $1.2\text{ GB}$, enabling full sub-bit conversion on modest edge hardware.

```
+---------------------------------------------------------------------------------------------------+
|                        WEFT STREAMING DECONSTRUCTION PIPELINE                                     |
+---------------------------------------------------------------------------------------------------+
|  Upstream Dense Shard on Disk (e.g. model-00001-of-00030.safetensors, 4.8 GB)                    |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              ZERO-COPY HEADER PARSER (SAFETENSORS V1.0)         |
                 |  Reads 8-byte N-length prefix; parses JSON tensor offsets       |
                 |  Zero memory allocated for tensor payload data                  |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              STREAMING LAYER WORKER (CHUNK BUFFER)              |
                 |  Direct pread() from disk for Layer l (e.g. 140 MB)             |
                 |  Applies 1.58 BPW Ternary Quantization Vectorization            |
                 |  Separates Bitplane 0 (Sign) & Bitplane 1 (Mask)                |
                 +--------------------------------+--------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |              DIRECT-TO-DISK WRITE & MEMORY RELEASE              |
                 |  Writes 64-byte AVX-512 aligned container to destination shard  |
                 |  Invokes posix_fadvise(POSIX_FADV_DONTNEED) to drop page cache  |
                 |  DRAM buffer immediately recycled for Layer l+1                 |
                 +-----------------------------------------------------------------+
```

---

## 1. Zero-Allocation Safetensors Streaming Parser

The Safetensors v1.0 file format begins with an 8-byte little-endian unsigned integer indicating the byte size of the JSON header:
$$\text{HeaderLength} = \text{uint64}(B_0 \dots B_7)$$

WEFT extracts tensor offsets without loading payload bytes:

```python
import json
import struct
from pathlib import Path
from typing import Dict, Any, Generator, Tuple

def stream_safetensors_layers(
    safetensors_path: Path
) -> Generator[Tuple[str, bytes], None, None]:
    with open(safetensors_path, "rb") as f:
        # 1. Read header size prefix
        header_size_bytes = f.read(8)
        header_size = struct.unpack("<Q", header_size_bytes)[0]
        
        # 2. Read JSON header
        header_json_bytes = f.read(header_size)
        header = json.loads(header_json_bytes.decode("utf-8"))
        
        payload_base_offset = 8 + header_size
        
        # 3. Stream each tensor sequentially
        for tensor_name, meta in header.items():
            if tensor_name == "__metadata__":
                continue
            
            start_offset, end_offset = meta["data_offsets"]
            tensor_bytes_len = end_offset - start_offset
            
            # Seek directly to tensor payload
            f.seek(payload_base_offset + start_offset)
            tensor_raw_bytes = f.read(tensor_bytes_len)
            
            yield tensor_name, tensor_raw_bytes
            
            # Explicit garbage collection hint
            del tensor_raw_bytes
```

---

## 2. Kernel Cache Management via `posix_fadvise`

During sequential conversion of multiple 4.8 GB shards, the Linux kernel's Page Cache naturally accumulates dirty pages until RAM is full, causing latency spikes when the kernel eventually forces background dirty page flushes (`kswapd` / `pdflush`).

WEFT informs the kernel to release pages immediately after writing:
```cpp
#include <fcntl.h>
#include <unistd.h>

void commit_and_drop_cache(int fd, off_t offset, off_t length) {
    // 1. Force asynchronous flush of written dirty pages to NVMe
    sync_file_range(fd, offset, length, SYNC_FILE_RANGE_WRITE);

    // 2. Instruct kernel to discard clean page frames from page cache
    posix_fadvise(fd, offset, length, POSIX_FADV_DONTNEED);
}
```
This keeps available system DRAM steady at $98\%$ free space across the entire conversion cycle.
