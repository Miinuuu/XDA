# XDA

**Representation-Aware Exponent-Direct Addressing for Efficient Shared Nonlinear Units**<br>
Min Wu Jeong · Chae Eun Rhee | Hanyang University | ICCAD 2026

[Paper](https://doi.org/10.1145/3831252.3834200) · [Hardware Flow](hw/table1/README.md) · [Artifacts](artifacts/README.md) · [RTL Encryption](hw/RTL_ENCRYPTION.md)

Direct FP16 LUT addressing from `{sign, exponent, top-K mantissa}` bits — no comparators and no floating-point multipliers. Supports **9 nonlinear functions** (`sigmoid`, `tanh`, `silu`, `mish`, `gelu`, `hardswish`, `exp`, `reciprocal`, `rsqrt`) at **1 FP16 result/cycle** (4-cycle latency).

> Synthesizable RTL under [`hw/`](hw/) is distributed as IEEE-1735 encrypted Verilog (Vivado 2024.x+; see [`hw/RTL_ENCRYPTION.md`](hw/RTL_ENCRYPTION.md)). The OpenROAD ASIC flow uses flattened generic-gate netlists.

## Demo

XDA integrated into the 16-lane vector processing unit (VPU) of an LLM accelerator running speculative decoding on an **AMD Alveo U200**:

<table>
  <tr>
    <td align="center" width="61%" valign="middle"><img src="assets/xda_u200_chat_demo.gif" alt="Interactive speculative decoding chat demo on Alveo U200"></td>
    <td align="center" width="39%" valign="middle"><img src="assets/xda_u200_board.jpg" alt="AMD Alveo U200 board used for the demo"></td>
  </tr>
  <tr>
    <td align="center"><sub>Live speculative-decoding chat demo (Alveo U200 draft model + CPU target).</sub></td>
    <td align="center"><sub>AMD Alveo U200 board used for the demo.</sub></td>
  </tr>
</table>

## ASIC Floorplan

[![XDA post-route Nangate45 ASIC layout](assets/xda_asic_floorplan.png)](assets/xda_asic_floorplan.png)

Post-route Nangate45 OpenROAD layout of the 4-stage XDA unit (`2× 256×16` dual-port function LUT SRAMs, `64×15` exponent-direct config ROM, and 4-stage interpolation datapath at **203.0 MHz**).

## Highlights

Post-PnR hardware comparison against the NLI baseline (`XDA` vs. `NLI`):

| Metric | NLI | **XDA** | Change |
|---|---:|---:|---:|
| FPGA CLB LUTs *(XCU200, 0 DSP)* | 2,092 | **1,012** | **−52%** |
| FPGA Fmax | 101.2 MHz | **147.3 MHz** | **1.45×** |
| FPGA energy / op *(SAIF)* | 0.37 nJ | **0.21 nJ** | **−43%** |
| ASIC logic area *(Nangate45)* | 13,027 µm² | **5,705 µm²** | **−56%** |
| ASIC total area *(logic + SRAM)* | 19,337 µm² | **12,674 µm²** | **−34%** |
| ASIC Fmax | 103.3 MHz | **203.0 MHz** | **2.0×** |

> Full FPGA/ASIC post-PnR reports, approximation error evaluations, and LLM task results are bundled in [`artifacts/`](artifacts/) and [`hw/table1/`](hw/table1/README.md).

## Quickstart

Requires Python 3, PyTorch, NumPy (`requirements.txt`), and Vivado/Vitis **2024.x+** for RTL simulation / U200 builds.

```bash
pip install -r requirements.txt

# End-to-end: SW optimization -> .mem generation -> RTL sim -> Vitis hw_emu -> run
./run_pipeline.sh                  # default: hw_emu, all 9 functions
./run_pipeline.sh --target hw      # real Alveo U200
./run_pipeline.sh --func sigmoid   # single function
```

<details>
<summary>Reproducing Paper Tables (1–3)</summary>

- **Table 1 (Post-PnR FPGA & ASIC)**: see [`hw/table1/README.md`](hw/table1/README.md) (`make -C hw/table1/fpga eda nli nnlut16`, `hw/table1/asic/run_asic_all.sh`).
- **Table 2 (LLM evaluation)**: `pip install -r requirements-llm.txt && python3 sw/llm_eval.py --model Qwen/Qwen2.5-7B-Instruct --mode nli_eda`.
- **Table 3 (FP16 & activation error)**: `cd sw && python3 run_all_experiments.py`.

</details>

## Layout

| Path | Contents |
|---|---|
| `hw/eda_u200/` | Standalone Alveo U200 kernel wrapper, 4-stage XDA engine, XRT host, and configs |
| `hw/table1/` | Post-PnR FPGA (Vivado) and ASIC (OpenROAD Nangate45) comparison flows |
| `gen/` | `.mem` LUT/ROM generators, exhaustive FP16 vectors, and bit-exact verification |
| `sw/` | Knapsack DP LUT allocator, PyTorch engine simulator, and LLM / error evaluation scripts |
| `artifacts/` | Pre-generated post-PnR reports, power logs, and paper evaluation outputs |
| `assets/` | U200 demo media and post-route ASIC floorplan |

<details>
<summary>Citation</summary>

```bibtex
@inproceedings{jeong2026xda,
  title     = {XDA: Representation-Aware Exponent-Direct Addressing for Efficient Shared Nonlinear Units},
  author    = {Jeong, Min Wu and Rhee, Chae Eun},
  booktitle = {Proceedings of the IEEE/ACM International Conference on Computer-Aided Design (ICCAD)},
  year      = {2026},
  publisher = {ACM},
  address   = {San Jose, CA, USA},
  doi       = {10.1145/3831252.3834200}
}
```

</details>
