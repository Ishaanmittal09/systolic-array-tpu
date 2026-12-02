#!/usr/bin/env python3
"""
Golden Reference Model for 4x4 INT8 Systolic Array Mini-TPU.

Generates deterministic randomized INT8 matrices (A, B), INT32 per-column
biases, ReLU/shift configs, and bit-exact expected INT32 & INT8 outputs
into tb/golden_vectors.hex for Verilog self-checking verification.
"""

import os
import random

N = 4
NUM_TESTS = 10
SEED = 20261202


def to_u32(val: int) -> int:
    return val & 0xFFFFFFFF


def post_proc_golden(acc: int, bias: int, relu_en: int, shift_amt: int) -> int:
    biased = acc + bias
    if relu_en and biased < 0:
        act = 0
    else:
        act = biased
    # Python >> on signed ints is arithmetic right shift (matches Verilog >>>)
    shifted = act >> shift_amt
    if shifted > 127:
        return 127
    if shifted < -128:
        return -128
    return shifted


def main() -> None:
    rng = random.Random(SEED)
    out_path = os.path.join(os.path.dirname(__file__), "..", "tb", "golden_vectors.hex")
    out_path = os.path.abspath(out_path)

    words = []
    for t in range(NUM_TESTS):
        mat_a = [[rng.randint(-128, 127) for _ in range(N)] for _ in range(N)]
        mat_b = [[rng.randint(-128, 127) for _ in range(N)] for _ in range(N)]
        bias = [rng.randint(-5000, 5000) for _ in range(N)]
        relu_en = t % 2
        shift_amt = rng.randint(4, 10)

        c_raw = [[0 for _ in range(N)] for _ in range(N)]
        c_quant = [[0 for _ in range(N)] for _ in range(N)]
        for i in range(N):
            for j in range(N):
                acc = sum(mat_a[i][k] * mat_b[k][j] for k in range(N))
                c_raw[i][j] = acc
                c_quant[i][j] = post_proc_golden(acc, bias[j], relu_en, shift_amt)

        # Pack per-test block (70 32-bit hex words):
        #   [0]      : relu_en
        #   [1]      : shift_amt
        #   [2..17]  : mat_a (16 signed INT8 sign-extended to 32-bit)
        #   [18..33] : mat_b (16 signed INT8 sign-extended to 32-bit)
        #   [34..37] : bias  (4 signed INT32)
        #   [38..53] : c_raw (16 signed INT32)
        #   [54..69] : c_quant (16 signed INT8 sign-extended to 32-bit)
        words.append(to_u32(relu_en))
        words.append(to_u32(shift_amt))
        for i in range(N):
            for j in range(N):
                words.append(to_u32(mat_a[i][j]))
        for i in range(N):
            for j in range(N):
                words.append(to_u32(mat_b[i][j]))
        for j in range(N):
            words.append(to_u32(bias[j]))
        for i in range(N):
            for j in range(N):
                words.append(to_u32(c_raw[i][j]))
        for i in range(N):
            for j in range(N):
                words.append(to_u32(c_quant[i][j]))

    with open(out_path, "w", encoding="utf-8") as f:
        for w in words:
            f.write(f"{w:08x}\n")

    print(f"Generated {NUM_TESTS} golden test vectors ({len(words)} words) -> {out_path}")


if __name__ == "__main__":
    main()
