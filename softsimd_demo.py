### `softsimd_demo.py`

import itertools

W_BITS = 2
A_BITS = 8
PRODUCT_BITS = 10
GUARD_BITS = 2
ACCUM_COUNT = 4
WORD_BITS = 32
EXTREME_ACTS = (-128, 127)


def signed_range(bits: int) -> range:
    # signed two's-complement bounds for `bits`
    bound = 1 << (bits - 1)
    return range(-bound, bound)


def sign_extend(value: int, bits: int) -> int:
    # grab bottom `bits` and interpret as signed
    mask = (1 << bits) - 1
    sign_bit = 1 << (bits - 1)
    truncated = value & mask
    return truncated - (1 << bits) if truncated >= sign_bit else truncated


def soft_simd_mac(pairs: list[tuple[int, int, int]], shift: int) -> tuple[int, int]:
    # pack two weights into one operand so one multiply updates both lanes
    acc = 0
    for act, w_low, w_high in pairs:
        packed_weights = (w_high << shift) + w_low
        acc += act * packed_weights

    # unpack lower and upper accumulated lanes
    low = sign_extend(acc, shift)
    high = (acc - low) >> shift
    return low, high


def check_lane_isolation(shift: int, label: str) -> tuple[int, int]:
    w_vals = list(signed_range(W_BITS))
    a_vals = list(signed_range(A_BITS))

    # check every single multiply with no accumulation
    single_errors = 0
    total_single = 0
    for act, w_low, w_high in itertools.product(a_vals, w_vals, w_vals):
        low, high = soft_simd_mac([(act, w_low, w_high)], shift)
        total_single += 1
        if (low, high) != (act * w_low, act * w_high):
            single_errors += 1

    # check worst-case accumulation overflow across k products
    acc_errors = 0
    total_acc = 0
    for acts in itertools.product(EXTREME_ACTS, repeat=ACCUM_COUNT):
        for w_low, w_high in itertools.product(w_vals, w_vals):
            pairs = [(act, w_low, w_high) for act in acts]
            low, high = soft_simd_mac(pairs, shift)
            expected_low = sum(act * w_low for act in acts)
            expected_high = sum(act * w_high for act in acts)
            total_acc += 1
            if (low, high) != (expected_low, expected_high):
                acc_errors += 1

    print(f"\n{label} (second weight shifted by {shift} bits)")
    print(f"  Single multiplications : {total_single - single_errors}/{total_single} correct")
    print(f"  Sums of {ACCUM_COUNT} products     : {total_acc - acc_errors}/{total_acc} correct")
    return single_errors, acc_errors


def show_example() -> None:
    # walk through one packed multiply and unpack both results
    act, w11, w21 = 100, 1, -2
    shift = PRODUCT_BITS + GUARD_BITS
    packed = (w21 << shift) + w11
    product = act * packed
    low = sign_extend(product, shift)
    high = (product - low) >> shift

    print("Worked example (one multiplication, two answers)")
    print(f"  Activation A1 = {act}, weights W11 = {w11}, W21 = {w21}")
    print(f"  Packed weight operand = W21 * 2^{shift} + W11 = {packed}")
    print(f"  One multiply: {act} x {packed} = {product}")
    print(f"  Lower {shift} bits -> A1*W11 = {low}   (expected {act * w11})")
    print(f"  Upper bits      -> A1*W21 = {high}   (expected {act * w21})")


def show_packing() -> None:
    # show how many weights pack into a single 32-bit word
    modes = ((8, "Mode 1"), (4, "Mode 2"), (2, "Mode 3"))
    print("\nData packing: how many weights fit in one 32-bit register")
    for bits, mode in modes:
        lanes = WORD_BITS // bits
        print(f"  {bits}-bit weights: {lanes:2d} per register -> 1 load instead of {lanes} ({mode})")


def main() -> None:
    print("=" * 64)
    print("MaRVIn soft SIMD simulation (2-bit weights x 8-bit activations)")
    print("=" * 64)
    show_example()
    show_packing()

    check_lane_isolation(PRODUCT_BITS + GUARD_BITS, "WITH guard bits (MaRVIn's design)")
    _, acc_err = check_lane_isolation(PRODUCT_BITS, "WITHOUT guard bits")

    print("\nConclusion:")
    print("  With 12-bit spacing, every result is correct: one multiplier gives two products.")
    if acc_err:
        print("  Without the 2 guard bits, single products still fit, but sums of")
        print(f"  {ACCUM_COUNT} products overflow into the neighbouring result and give wrong answers.")


if __name__ == "__main__":
    main()