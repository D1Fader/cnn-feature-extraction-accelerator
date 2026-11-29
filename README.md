# CNN Feature-Extraction Accelerator

A pipelined SystemVerilog hardware accelerator for the feature-extraction stage of a convolutional neural network. It reads a 32×32 image and eight 4×4 kernels from DRAM, runs convolution, Leaky ReLU, zero extension, average pooling and clipping in hardware, and writes eight 15×15 feature maps back to DRAM. It produces one finished output pixel per clock cycle.

| Result | Value |
|---|---|
| Cycles per image | **3,159** (target budget ≈ 3,700) |
| Clock period | **5.5 ns** (Nangate 45 nm, slow corner) |
| Time per image | ≈ 17.4 µs |
| Cell area | **72,911.79 µm²** (30,388 cells) |
| Setup / hold slack | +0.0001 ns / +0.0153 ns, both met |
| Functional tests | 17 / 17 test images, 100% byte-exact output |
| DRAM bus utilization | ≈ 97% |

---

## What it computes

For each of the 8 kernels *k*:

1. **Convolution.** A 4×4 kernel slides over the 32×32 signed 8-bit image with stride 1, giving a 29×29 map. Each output is a 16-term dot product (6,728 dot products in total).
2. **Leaky ReLU.** Positive values pass through. Negative values are divided by 4, rounding toward zero: `(x + 3) >>> 2`.
3. **Zero extension.** One zero row and one zero column are added, giving 30×30.
4. **2×2 average pooling.** Sum each non-overlapping 2×2 tile and divide by 4, rounding toward zero. Result: 15×15.
5. **Clipping.** Saturate to the signed 8-bit range [−128, 127].
6. **Output formatting.** Add 128 (implemented as a bit-7 flip). Each 15-byte row is padded to 16 bytes and written to DRAM.

| Memory region | Address range | Contents |
|---|---|---|
| Kernels | `0x000 – 0x07F` | 8 kernels × 16 bytes |
| Input image | `0x100 – 0x4FF` | 32 rows × 32 bytes |
| Output maps | `0x600 – 0xD7F` | 8 maps × 15 rows × 16 bytes |

---

## Architecture

The design moves 3,072 bytes over an 8-bit DRAM bus (128 kernel bytes, 1,024 image bytes, 1,920 output bytes). At one byte per cycle the bus is the bottleneck, not the arithmetic. The architecture is therefore built around keeping that bus busy every cycle and hiding all computation underneath the transfers.

```mermaid
flowchart LR
    DRAM_IN[(DRAM)] -->|dout, 8 b| CAP[dram_read_capture]
    CAP -->|32 b words| KS[kernel_storage<br/>flip-flops]
    CAP -->|32 b words| IRB[image_row_buffer<br/>SRAM 64×32]
    IRB -->|32 b| WIN[image_column_window<br/>5×8 pixel registers]
    WIN -->|5×5 patch| CONV[convolution_array<br/>4 units × 16 multipliers]
    KS -->|16 weights| CONV
    CONV -->|4 × 20 b| POST[post_processing<br/>ReLU · pool · clip]
    POST -->|1 byte/cycle| STG[output_staging_buffer<br/>ping-pong SRAM 64×32]
    STG -->|2 × 32 b| SER[dram_write_serializer]
    SER -->|din, oe| DRAM_OUT[(DRAM)]
    CU{{control unit}} -.-> CAP & IRB & WIN & KS & CONV & STG & SER
```

### Key design decisions

- **Streaming dataflow.** Image rows are processed as they arrive instead of loading the whole image first. Loading everything, then computing, then writing would leave the bus idle during computation (≈ 4,900 cycles). Streaming overlaps reads, computation and writes, and needs only an 8-row circular row buffer (256 B) instead of the full 1 KB image.
- **Pooling-tile compute order.** One pooled output pixel depends on a 2×2 block of convolution outputs, which together read a single **5×5 image patch**. The four convolutions for that block run in the same cycle, so each cycle produces one finished output byte and no intermediate feature map is ever stored. The loop order is pooled row → tile column → kernel (innermost): the patch stays in place for 8 cycles while the kernel changes each cycle, then it slides 2 columns.
- **64 multipliers, sized to the bus.** Four 16-multiplier convolution units compute one pooled row (15 tiles × 8 kernels) in 120 cycles, while the bus needs 192 cycles to move that row's data. Compute always finishes first. Fewer units would make compute the bottleneck; more would add area with no cycle benefit.
- **Flip-flops or SRAM by access pattern.** Data needed in parallel every cycle lives in flip-flops: the 5×5 patch window (25 bytes per cycle) and the kernel weights (16 bytes per cycle). Data stored and fetched a word at a time lives in dual-port SRAM: the image row buffer and the output staging buffer.
- **Exact, minimal bit widths.** The worst-case dot product is 16 × (−128 × −128) = 2¹⁸, so 20-bit convolution results and 22-bit pool sums are exact. That's narrower and cheaper than 32-bit arithmetic, with identical results.
- **Tagged pipeline.** A tag `{valid, kernel, tile column, pooled row}` travels with the data through every pipeline stage. The masking logic and output buffer use it to know which pixel they hold, with no extra bookkeeping in the controller.

### Compute pipeline

| Stage | Work | Ends in register |
|---|---|---|
| S0 | 5×5 patch and kernel weights presented | patch window, kernel output register |
| S1 | 64 signed 8×8 multiplies + adder levels 1–2 | partial-sum registers (4 × 18 b per unit) |
| S2 | adder levels 3–4 | convolution results (4 × 20 b) |
| S3 | edge masking (zero extension), Leaky ReLU ×4, pool sum | pool sum (22 b) |
| S4 | divide by 4 toward zero, clip, bit-7 flip | output byte + tag |

### Module hierarchy

| Path | Module | Function |
|---|---|---|
| Read | `dram_read_capture` | Packs DRAM bytes into 32-bit words; a 6-stage tag pipeline matches the read latency so each word knows its destination |
| Read | `kernel_storage` | 32 × 32-bit kernel rows in flip-flops; delivers one full kernel (128 bits) per cycle |
| Read | `image_row_buffer` | `sram_64x32_1r1w` holding 8 image rows, addressed by `{row[2:0], word}` |
| Compute | `image_column_window` | 5 rows × 8 pixels; load, shift-by-2 and shift-with-refill operations |
| Compute | `convolution_array` | 4 × `convolution_unit` (16 multipliers + 4-level adder tree each) |
| Compute | `post_processing` | Masking, Leaky ReLU, pool sum, divide by 4 toward zero, clip, +128 |
| Write | `output_staging_buffer` | Packs bytes per map; ping-pong `sram_64x32_1r1w`, one pooled row per half |
| Write | `dram_write_serializer` | Two 32-bit shift registers send 8 bytes MSB-first on `din` with `oe` |
| Control | `main_phase_controller` | `IDLE → LOAD_KERNELS → STREAM → DRAIN → FINISH`; drives `ready` |
| Control | `dram_command_scheduler` | Chooses READ / WRITE / IDLE every cycle, enforces command spacing, runs an 11-stage write pipeline |
| Control | `compute_sequencer` | `WAIT_FOR_ROW → PRIME (12 cycles) → TILE (120 cycles) → ROW_DONE` per pooled row |
| Control | `control_status_counters` | Tracks kernel and image rows received, pooled rows finished and staging halves full |

### Control and DRAM scheduling

The DRAM model uses 8-byte bursts on an 8-bit bus, sent most-significant byte first, with fixed minimum command spacing (READ→READ and WRITE→WRITE 8 cycles, WRITE→READ 7, READ→WRITE 9). With that spacing, consecutive bursts sit back to back on the bus with no idle cycles.

- **Reads have priority**, but may run at most 8 image rows ahead of computation. That bound guarantees the scheduler always turns to writes in time, so the system cannot deadlock.
- **Writes are issued** whenever no read is waiting and a staging-buffer half holds a completed pooled row.
- **Every control signal is issued early by its target's latency**: SRAM reads 2 cycles ahead, kernel selection 1 cycle ahead, write-serializer controls from a per-WRITE delay pipeline. That way data, weights and tags meet in the same cycle.

---

## Verification

Verification was done bottom-up, with each level checked before the next was built:

1. **Python reference model.** A bit-exact software model of the full pipeline reproduced every expected output byte and was used to generate intermediate values (convolution sums, pool sums) for debugging.
2. **Module tests in Icarus Verilog.** Each module was tested on its own with targeted and random stimulus, including worst-case arithmetic (all −128 inputs), clipping in both directions, edge masking and back-to-back DRAM bursts.
3. **Path integration tests.** The read, compute and write paths were each tested together against a cycle-accurate DRAM model, checking byte order, command spacing and `oe` timing.
4. **Full-system simulation in Questa.** The complete design was run against 17 test images, with 100% byte-exact output and no writes outside the output region. Back-to-back runs without reset were also verified.

All RTL is also lint-checked with Icarus Verilog (`-g2012 -Wall`) to catch implicit nets and width mismatches.

---

## Synthesis

| Setting | Value |
|---|---|
| Tool | Synopsys Design Compiler |
| Library | Nangate 45 nm Open Cell Library |
| Timing corner | Slow (SS, 0.9 V, 100 °C) for setup; fast corner for hold fixing |
| Memories | OpenRAM `sram_64x32_1r1w` macros (×2) |
| Compile | `compile_ultra` |
| Area constraint | `set_max_area 0` |

The final clock period was found by sweeping both the compile strategy and the target period. The figure of merit is period × area, since the cycle count is fixed by the DRAM bus.

| Compile | Period | Setup | Area (µm²) | Period × area |
|---|---|---|---|---|
| medium effort | 10.0 ns | met | 71,108 | 711,000 |
| medium effort | 7.0 ns | violated | 75,942 | — |
| `compile_ultra` | 7.0 ns | met | 68,968 | 482,800 |
| `compile_ultra` | 6.0 ns | met | 71,160 | 427,000 |
| **`compile_ultra`** | **5.5 ns** | **met** | **72,912** | **401,000** |
| `compile_ultra` | 5.0 ns | violated | 75,374 | — |

`compile_ultra` produced a design that was both faster and smaller than medium effort, for a 44% improvement in period × area over the baseline. The critical path runs from the patch-window registers through one multiplier and two adder levels into the stage S1 partial-sum registers. No latches are inferred.

---

## Repository layout

```
cnn-feature-extraction-accelerator/
├── rtl/
│   └── dut.sv                    # complete design: top level + all modules
├── synthesis_reports/
│   ├── cell_report_final.rpt     # area and cell count
│   ├── timing_max_slow.rpt       # setup timing before hold fixing
│   ├── timing_max_slow_holdfixed_tut1.rpt   # final setup timing
│   └── timing_min_fast_holdcheck_tut1.rpt   # hold timing
└── docs/                         # design diagrams and report
```

The testbench, DRAM/SRAM simulation models and test vectors were provided as part of a licensed environment and are not included.

## Tools

SystemVerilog · Siemens Questa · Icarus Verilog · Synopsys Design Compiler · OpenRAM · Nangate 45 nm library · Python · Linux