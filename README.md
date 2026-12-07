# MaRVIn-Sim

Small Python simulations of the ideas in: G. Armeniakos, A. Maras, S. Xydis and D. Soudris, "MaRVIn: A Cross-Layer Mixed-Precision RISC-V Framework for DNN Inference From ISA Extension to Hardware Acceleration," IEEE TCAD, vol. 45, no. 5, May 2026.

These are simplified models that run on a normal laptop. They do not simulate the real hardware cycle by cycle.

`softsimd_demo.py` | Data packing and soft SIMD in mode 3 at the bit level, and why the 2 guard bits are required and necessary.

`speedup_model.py` | An instruction-count model of each mode's setup, compared with the paper's figure 9.

`mixed_precision_search.py` | Mixed-precision quantization of a small neural network, exhuastive vs. greedy search, and the Pareto front.

`speedup_vs_paper.png` | A visual representation of this experiment's speedup results vs. the paper's figure 9.

`pareto_front.png` | A visual representation of the 729 different configurations, and then the greedy search and the Pareto Front.

## Run
```
pip install -r requirements.txt
python softsimd_demo.py
python speedup_model.py
python mixed_precision.py
```
