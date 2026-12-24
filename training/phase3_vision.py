"""Paired development-set resize timing. Run in .venv-training."""

from time import perf_counter
from .phase3_probe import sample, report
from training.desk_preview import Policy, OUTPUT, RUN
from training.desk_env import Desktop, LETTERS


def run():
    with sample() as rows:
        start = perf_counter()
        policy = Policy(OUTPUT / "deskforge-base", RUN / "reward", LETTERS)
        print("load", perf_counter() - start, rows[-1])
        image, prompt = Desktop(0, "dev").view()
        start = perf_counter()
        policy.select(image, prompt)
        print("first", perf_counter() - start, rows[-1])
        full, small = (512, 288), (384, 216)
        stats = {full: [], small: []}
        hits = {full: 0, small: 0}
        for i in range(24):
            scene = Desktop(i, "dev")
            image, prompt = scene.view()
            for size in (full, small) if i % 2 == 0 else (small, full):
                start = perf_counter()
                answer = policy.select(image if size == full else image.resize(size), prompt)
                stats[size].append((perf_counter() - start) * 1000)
                hits[size] += answer == scene.expert()
            if i % 6 == 0:
                print(i, rows[-1], hits, flush=True)
        for size in stats:
            print(size, report(stats[size]), hits[size])
        print(
            "peak torch allocated/reserved",
            policy.torch.cuda.max_memory_allocated() / 2**20,
            policy.torch.cuda.max_memory_reserved() / 2**20,
        )


if __name__ == "__main__":
    run()
