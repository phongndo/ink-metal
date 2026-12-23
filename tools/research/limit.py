"""How far is 5x? Counts the multiplications of a prompt token and divides the measured peak rates by them.

Peak rates in TMAC/s on an M5 Pro with 20 GPU cores, from loops that stay in registers: the GPU's matrix unit with int8
operands, its ordinary arithmetic in half precision, the Neural Engine on a dense int8 product, the CPU with Accelerate.
usage: python3 tools/research/limit.py
"""

MATRIX, ARITHMETIC, NEURAL, CPU = 32.6, 7.5, 3.70, 1.31
HIDDEN, INNER, HEADS, DIM, KEYS, TOP, WINDOW = 2304, 1152, 24, 128, 1024, 8, 1024
VISITS, FULL = 48, 8  # visits of layers, and those that attend to the whole text
SPLASH = {2261: 2303.4, 7557: 2424.0}  # the fastest other engine: prompt tokens: tok/s
STEP = {8: 30.2, 16: 39.4, 32: 53.1, 64: 68.4}  # rows: measured ms of a pass
DRAFT, SHORT, NOW = 2.4, 96.61, 4.1  # ms of drafting and the rest, Splash's tok/s, tokens a step today


def main() -> None:
    experts = TOP * (HIDDEN * 2 * INNER + INNER * HIDDEN)
    dense = HIDDEN * (2 * HEADS * DIM + 384 + 2 * KEYS + HEADS) + HEADS * DIM * HIDDEN + HIDDEN * 128
    product = 1.0
    for length, theirs in SPLASH.items():
        near = (WINDOW**2 / 2 + (length - WINDOW) * WINDOW) / length
        seen = (VISITS - FULL) * near + FULL * length / 2
        total = VISITS * (experts + dense) + seen * HEADS * DIM * 2
        print(
            f"{length} tokens: {total / 1e9:.2f} billion multiplications a token, attention {seen * 6144 / total:.0%}"
        )
        for name, rate in (
            ("matrix unit", MATRIX),
            ("whole GPU", MATRIX + ARITHMETIC),
            ("whole chip", MATRIX + ARITHMETIC + NEURAL + CPU),
        ):
            most = rate * 1e12 / total
            print(f"  {name:12} {rate:5.1f} TMAC/s: at most {most:5.0f} tok/s, {most / theirs:.2f}x")
        product *= MATRIX * 1e12 / total / theirs
    need = (5**4 / product) ** 0.5
    print(f"with both prompts at the matrix unit's limit, a mean of 5x needs {need:.1f}x on answers")
    for rows, ms in STEP.items():
        five, more = (f * SHORT * (ms + DRAFT) / 1e3 for f in (5, need))
        print(f"  {rows} rows, {ms} ms: {five:.1f} right tokens a step for 5x, {more:.1f} for {need:.1f}x (now {NOW})")


if __name__ == "__main__":
    main()
