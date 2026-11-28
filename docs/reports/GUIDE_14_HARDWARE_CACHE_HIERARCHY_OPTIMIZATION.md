# Deep Technical Guide 14: L1/L2/L3 Cache Hierarchy Optimization & Cacheline Alignment

**Stratum Research Group • Nicholas Charles Mynhardt • Apache-2.0**

---

### Executive Summary & The Cacheline Bottleneck
Modern CPU memory hierarchies transfer data between DRAM and processor cores in discrete units called **Cachelines (64 bytes / 512 bits)**:
- **L1 Data Cache:** $32\text{ KB} - 48\text{ KB}$ per core ($4-5$ clock cycles latency).
- **L2 Cache:** $1\text{ MB}$ per core ($12-14$ clock cycles latency).
- **L3 Cache:** $32\text{ MB} - 96\text{ MB}$ shared ($40-50$ clock cycles latency).
- **System DRAM:** $60-80\text{ ns}$ latency ($200-300$ clock cycles latency).

If a 512-bit vector read is misaligned (i.e. memory address $A \not\equiv 0 \pmod{64}$):
1. The 64-byte vector spans across **two distinct physical cachelines**.
2. The CPU memory execution unit must issue **two separate memory transactions**, wait for two cache fills, and execute internal hardware stitching to assemble the register.
3. If the cacheline crosses a $4\text{ KB}$ page boundary, a **split-lock penalty** of up to 100 clock cycles is incurred.

WEFT establishes the **Strict 64-Byte Cacheline Boundary Standard**: Every file header, tensor descriptor, scale block, and bitplane matrix row is strictly aligned to a 64-byte boundary.

```
+---------------------------------------------------------------------------------------------------+
|                        WEFT 64-BYTE CACHELINE ALIGNMENT COMPARISON                                |
+---------------------------------------------------------------------------------------------------+
|  Misaligned Load (Unaligned Offset 0x1004):                                                       |
|  [ Cacheline N (0x1000 - 0x103F) ] ------> 60 bytes read                                          |
|  [ Cacheline N+1 (0x1040 - 0x107F) ] ---->  4 bytes read                                          |
|  Hardware Result: 2 Cache Accesses + Execution Stall (Split-Line Penalty)                         |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
                 +-----------------------------------------------------------------+
                 |  WEFT Strictly Aligned Load (Aligned Offset 0x1000):             |
                 |  [ Cacheline N (0x1000 - 0x103F) ] ------> Exactly 64 bytes read|
                 |  Hardware Result: Single 1-Cycle Vector Read (_mm512_load_si512)|
                 |  Zero bus stalls; 100% L1 Data Cache Line Utilization           |
                 +-----------------------------------------------------------------+
```

---

## 1. C++ Alignment Primitives & Allocators

```cpp
#include <immintrin.h>
#include <cstdlib>
#include <cstdint>

template <typename T>
T* weft_aligned_alloc(size_t elements) {
    size_t bytes = elements * sizeof(T);
    // Align total allocation to 64 bytes
    size_t remainder = bytes % 64;
    if (remainder != 0) {
        bytes += (64 - remainder);
    }

    void* ptr = nullptr;
    // POSIX 64-byte aligned heap allocation
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        return nullptr;
    }
    return static_cast<T*>(ptr);
}
```
All WEFT sub-bit shards on disk enforce:
$$\text{HeaderLength} = 64 \text{ bytes}, \quad \text{TensorOffset} \equiv 0 \pmod{64}$$
