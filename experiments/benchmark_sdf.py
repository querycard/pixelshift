"""Run from the repo root with python -m experiments.benchmark_sdf."""
from statistics import median
from time import perf_counter
import numpy as np
from game.sdf import compute_sdf, _build_sdf, _reference_edt_2d


def measure(fn, frames):
    times = []
    for mask in frames:
        start = perf_counter()
        fn(mask)
        times.append(1000 * (perf_counter() - start))
    return median(times)


def main():
    rng = np.random.default_rng(23)
    print('block,original_ms,changed_ms,unchanged_ms')
    for block in (4, 8, 16):
        frames = rng.random((21, 480//block, 640//block)) < .35
        for mask in frames:
            np.testing.assert_array_equal(compute_sdf(mask), _build_sdf(mask, _reference_edt_2d))
        old = measure(lambda m: _build_sdf(m, _reference_edt_2d), frames)
        new = measure(compute_sdf, frames)
        same = measure(compute_sdf, [frames[-1]] * len(frames))
        print(f'{block},{old:.5f},{new:.5f},{same:.5f}')


if __name__ == '__main__':
    main()
