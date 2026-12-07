### `mixed_precision_search.py`

import itertools
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler

BITS = (8, 4, 2)
WORD_BITS = 32
BASELINE_INSTR_PER_MAC = 4
MACS_PER_INSTR = {8: 4, 4: 8, 2: 16}
LOWER_BIT = {8: 4, 4: 2}
MODE_BY_WEIGHT_BITS = {8: "Mode 1", 4: "Mode 2", 2: "Mode 3"}
SEED = 0

LayerConfig = tuple[int, int]
Point = tuple[float, float, list[LayerConfig]]


def quantize_weights(weights: np.ndarray, bits: int) -> np.ndarray:
    # symmetric fake-quantize to signed integers and scale back
    qmax = (1 << (bits - 1)) - 1
    scale = float(np.max(np.abs(weights))) / max(qmax, 1)
    quantized = np.clip(np.round(weights / scale), -(qmax + 1), qmax)
    return quantized * scale


def quantize_activations(activations: np.ndarray, bits: int, max_val: float) -> np.ndarray:
    # unsigned fake-quantize (inputs/relu outputs are >= 0)
    levels = (1 << bits) - 1
    scale = max_val / levels
    return np.clip(np.round(activations / scale), 0, levels) * scale


class QuantizedMLP:
    def __init__(self, mlp: MLPClassifier, x_calib: np.ndarray) -> None:
        self.weights = mlp.coefs_
        self.biases = mlp.intercepts_
        self.act_max: list[float] = []

        # calibrate input activation clip thresholds on training data
        hidden = x_calib
        last_idx = len(self.weights) - 1
        for layer_idx, (w_mat, b_vec) in enumerate(zip(self.weights, self.biases)):
            self.act_max.append(float(np.percentile(hidden, 99.9) + 1e-9))
            hidden = hidden @ w_mat + b_vec
            if layer_idx < last_idx:
                hidden = np.maximum(hidden, 0)

    def predict(self, x_data: np.ndarray, config: list[LayerConfig]) -> np.ndarray:
        # run quantized forward pass layer by layer
        hidden = x_data
        last_idx = len(self.weights) - 1
        for layer_idx, ((w_bits, a_bits), w_mat, b_vec) in enumerate(
            zip(config, self.weights, self.biases)
        ):
            q_act = quantize_activations(hidden, a_bits, self.act_max[layer_idx])
            q_w = quantize_weights(w_mat, w_bits)
            hidden = q_act @ q_w + b_vec
            if layer_idx < last_idx:
                hidden = np.maximum(hidden, 0)
        return hidden.argmax(axis=1)


def layer_macs(mlp: MLPClassifier) -> list[int]:
    return [int(w_mat.shape[0] * w_mat.shape[1]) for w_mat in mlp.coefs_]


def estimate_speedup(config: list[LayerConfig], macs_per_layer: list[int]) -> float:
    # same simplified instruction ratio as speedup_model.py
    baseline = sum(macs * BASELINE_INSTR_PER_MAC for macs in macs_per_layer)
    mixed = sum(
        macs / MACS_PER_INSTR[w_bits]
        + macs / (WORD_BITS // w_bits)
        + macs / (WORD_BITS // a_bits)
        for (w_bits, a_bits), macs in zip(config, macs_per_layer)
    )
    return baseline / mixed


def pareto_front(points: list[Point]) -> list[Point]:
    # keep points where no other config has both higher speedup and lower loss
    front: list[Point] = []
    for speedup_val, loss_val, cfg in points:
        is_dominated = any(
            (other_s >= speedup_val and other_l <= loss_val)
            and (other_s > speedup_val or other_l < loss_val)
            for other_s, other_l, _ in points
        )
        if not is_dominated:
            front.append((speedup_val, loss_val, cfg))
    return sorted(front)


def run_exhaustive_search(
    combos: list[LayerConfig],
    n_layers: int,
    evaluate_fn,
) -> tuple[list[Point], list[Point], float]:
    # brute-force all 9^3 = 729 configs
    t0 = time.time()
    all_points: list[Point] = []
    for raw_cfg in itertools.product(combos, repeat=n_layers):
        cfg = list(raw_cfg)
        speedup_val, loss_val, _ = evaluate_fn(cfg)
        all_points.append((speedup_val, loss_val, cfg))
    elapsed = time.time() - t0
    return all_points, pareto_front(all_points), elapsed


def run_greedy_search(
    n_layers: int,
    evaluate_fn,
) -> tuple[list[Point], list[Point], int, float]:
    # start at W8A8 everywhere and step down whichever single bit-width gives best speedup/loss
    t0 = time.time()
    cfg: list[LayerConfig] = [(8, 8)] * n_layers
    speedup_val, loss_val, _ = evaluate_fn(cfg)
    trajectory: list[Point] = [(speedup_val, loss_val, list(cfg))]
    eval_count = 1

    while True:
        best_candidate = None
        for layer_idx in range(n_layers):
            for field_idx in (0, 1):  # 0 = weights, 1 = activations
                current_bits = cfg[layer_idx][field_idx]
                if current_bits not in LOWER_BIT:
                    continue

                candidate: list[LayerConfig] = list(cfg)
                updated_pair = list(candidate[layer_idx])
                updated_pair[field_idx] = LOWER_BIT[current_bits]
                candidate[layer_idx] = (updated_pair[0], updated_pair[1])

                cand_s, cand_loss, _ = evaluate_fn(candidate)
                eval_count += 1

                # rank moves by speedup gained per percentage point of accuracy lost
                speed_gain = cand_s - speedup_val
                loss_delta = max(cand_loss - loss_val, 0.05)
                score = speed_gain / loss_delta

                if best_candidate is None or score > best_candidate[0]:
                    best_candidate = (score, candidate, cand_s, cand_loss)

        if best_candidate is None:
            break

        _, cfg, speedup_val, loss_val = best_candidate
        trajectory.append((speedup_val, loss_val, list(cfg)))

    elapsed = time.time() - t0
    return trajectory, pareto_front(trajectory), eval_count, elapsed


def plot_pareto(
    all_points: list[Point],
    true_front: list[Point],
    greedy_points: list[Point],
    eval_count: int,
    output_path: str = "pareto_front.png",
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        [pt[0] for pt in all_points],
        [pt[1] for pt in all_points],
        s=10,
        color="#B0B7C3",
        label="All 729 configurations",
    )
    ax.plot(
        [pt[0] for pt in true_front],
        [pt[1] for pt in true_front],
        "o-",
        color="#2E86AB",
        label="True Pareto front (exhaustive)",
    )
    ax.plot(
        [pt[0] for pt in greedy_points],
        [pt[1] for pt in greedy_points],
        "s--",
        color="#E07A2F",
        label=f"Greedy search path ({eval_count} evaluations)",
    )
    ax.set_xlabel("Estimated speedup vs. baseline (x)")
    ax.set_ylabel("Accuracy loss (percentage points, lower is better)")
    ax.set_title("Mixed-precision search: speed vs. accuracy trade-off")
    ax.set_ylim(bottom=-2, top=min(40, max(pt[1] for pt in all_points) + 2))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    x_raw, y_raw = load_digits(return_X_y=True)
    x_scaled = MinMaxScaler().fit_transform(x_raw)

    # 60 / 20 / 20 stratified split
    x_train, x_temp, y_train, y_temp = train_test_split(
        x_scaled, y_raw, test_size=0.4, random_state=SEED, stratify=y_raw
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )

    print("Training a 3-layer network (64 -> 128 -> 64 -> 10) ...")
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=SEED)
    mlp.fit(x_train, y_train)
    full_val = mlp.score(x_val, y_val)
    full_test = mlp.score(x_test, y_test)
    print(f"Full-precision accuracy: validation {full_val:.1%}, test {full_test:.1%}")

    qmlp = QuantizedMLP(mlp, x_train)
    macs_per_layer = layer_macs(mlp)
    n_layers = len(macs_per_layer)
    combos: list[LayerConfig] = list(itertools.product(BITS, BITS))

    def evaluate(config: list[LayerConfig]) -> tuple[float, float, float]:
        acc = float(np.mean(qmlp.predict(x_val, config) == y_val))
        return estimate_speedup(config, macs_per_layer), (full_val - acc) * 100, acc

    # drop one layer's weights to 2-bit at a time to see where accuracy breaks
    print("\nLayer sensitivity (one layer at 2-bit weights, others at 8-bit):")
    for layer_idx in range(n_layers):
        probe_cfg: list[LayerConfig] = [(8, 8)] * n_layers
        probe_cfg[layer_idx] = (2, 8)
        _, loss_val, _ = evaluate(probe_cfg)
        print(f"  Layer {layer_idx + 1}: accuracy loss {loss_val:+.1f} points")

    all_points, true_front, t_exh = run_exhaustive_search(combos, n_layers, evaluate)
    greedy_points, greedy_front, eval_count, t_greedy = run_greedy_search(n_layers, evaluate)

    true_cfg_set = {tuple(cfg) for _, _, cfg in true_front}
    exact_matches = sum(1 for _, _, cfg in greedy_front if tuple(cfg) in true_cfg_set)

    print(f"\nExhaustive search: {len(all_points)} configurations evaluated in {t_exh:.1f}s")
    print(
        f"Greedy search:     {eval_count} configurations evaluated in {t_greedy:.2f}s "
        f"({len(all_points) / eval_count:.0f}x fewer evaluations)"
    )
    print(
        f"True Pareto front: {len(true_front)} configurations; "
        f"greedy found {exact_matches} of them exactly"
    )

    # grab fastest config within 1 percentage point validation loss and check on test set
    within_1pt = [pt for pt in true_front if pt[1] <= 1.0]
    if within_1pt:
        best_s, _, best_cfg = max(within_1pt)
        test_acc = float(np.mean(qmlp.predict(x_test, best_cfg) == y_test))
        print("\nFastest configuration with <= 1 point validation accuracy loss:")
        for layer_idx, (w_bits, a_bits) in enumerate(best_cfg):
            mode_label = MODE_BY_WEIGHT_BITS[w_bits]
            print(f"  Layer {layer_idx + 1}: W{w_bits}A{a_bits}  ({mode_label})")
        print(
            f"  Estimated speedup {best_s:.1f}x | test accuracy {test_acc:.1%} "
            f"(full precision {full_test:.1%})"
        )

    plot_pareto(all_points, true_front, greedy_points, eval_count)
    print(f"\nSaved chart: pareto_front.png   (total run time {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()