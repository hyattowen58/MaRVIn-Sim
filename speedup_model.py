### `speedup_model.py`

import matplotlib.pyplot as plt
import numpy as np

BIT_WIDTHS = (8, 4, 2)
WORD_BITS = 32
BASELINE_INSTR_PER_MAC = 4  # load w + load a + mul + add
MACS_PER_INSTR = {8: 4, 4: 8, 2: 16}
MODE_NAMES = {8: "Mode 1", 4: "Mode 2", 2: "Mode 3"}

# approx speedup numbers eyeballed from fig 9 in the paper
PAPER_FIG9 = {
    "W8A8": 11.0,
    "W4A8": 17.5,
    "W2A8": 29.0,
    "W2A2": 38.5,
}

# 3x3 conv, 32 in channels, 32 out channels, 16x16 output feature map
LAYER_MACS = 3 * 3 * 32 * 32 * 16 * 16


def baseline_instructions(macs: int) -> int:
    return macs * BASELINE_INSTR_PER_MAC


def marvin_instructions(macs: int, w_bits: int, a_bits: int) -> float:
    # custom mac instructions + packed weight/activation loads
    compute = macs / MACS_PER_INSTR[w_bits]
    weight_loads = macs / (WORD_BITS // w_bits)
    act_loads = macs / (WORD_BITS // a_bits)
    return compute + weight_loads + act_loads


def compute_speedup_rows(macs: int) -> list[tuple[str, str, float]]:
    rows: list[tuple[str, str, float]] = []
    base = baseline_instructions(macs)
    for w_bits in BIT_WIDTHS:
        for a_bits in BIT_WIDTHS:
            marvin = marvin_instructions(macs, w_bits, a_bits)
            rows.append((f"W{w_bits}A{a_bits}", MODE_NAMES[w_bits], base / marvin))
    return rows


def plot_speedup_comparison(
    rows: list[tuple[str, str, float]],
    output_path: str = "speedup_vs_paper.png",
) -> None:
    names = [row[0] for row in rows]
    model_values = [row[2] for row in rows]
    positions = np.arange(len(names))
    bar_width = 0.4

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        positions - bar_width / 2,
        model_values,
        bar_width,
        label="Our simplified model",
        color="#2E86AB",
    )

    # only plot paper bars for the configs shown in fig 9
    paper_indices = [idx for idx, name in enumerate(names) if name in PAPER_FIG9]
    paper_values = [PAPER_FIG9[names[idx]] for idx in paper_indices]
    ax.bar(
        [idx + bar_width / 2 for idx in paper_indices],
        paper_values,
        bar_width,
        label="Paper, Fig. 9 (approx.)",
        color="#E07A2F",
    )

    for idx, val in enumerate(model_values):
        ax.text(idx - bar_width / 2, val + 0.5, f"{val:.1f}x", ha="center", fontsize=9)

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{name}\n{mode}" for name, mode, _ in rows])
    ax.set_ylabel("Speedup vs. baseline Ibex (x)")
    ax.set_title("Estimated speedup per precision: simplified model vs. MaRVIn paper")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    rows = compute_speedup_rows(LAYER_MACS)

    print(f"Layer size: {LAYER_MACS:,} multiply-accumulates")
    print(f"{'Config':<7}{'Mode':<8}{'Model speedup':>15}{'Paper (Fig. 9, approx.)':>26}")
    for name, mode, speedup_val in rows:
        paper_val = PAPER_FIG9.get(name)
        paper_txt = f"~{paper_val:.1f}x" if paper_val is not None else "-"
        print(f"{name:<7}{mode:<8}{speedup_val:>14.1f}x{paper_txt:>26}")

    plot_speedup_comparison(rows)
    print("\nSaved chart: speedup_vs_paper.png")
    print("\nWhy the paper's numbers are higher: the real baseline also loses cycles to")
    print("pipeline stalls and loop overhead (about 30% of cycles, per the paper),")
    print("which MaRVIn's fewer instructions and memory accesses also remove.")


if __name__ == "__main__":
    main()