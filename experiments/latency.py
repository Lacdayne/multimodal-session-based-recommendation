"""Paired wall-clock timings for CPU top-10 requests in one Linux process."""

import json
import platform
import resource
import statistics
from time import perf_counter_ns

import torch

from grocery.data.batches import ROOT
from grocery.inference import load_demo, recommend
from .cached import CachedDemo


def summary(times):
    return {"p50_ms": round(statistics.median(times), 3),
            "p95_ms": round(statistics.quantiles(times, n=100, method="inclusive")[94], 3),
            "samples_ms": times}


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    model = load_demo()
    source = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    data = source.split('<script id="recordings" type="application/json">')[1].split("</script>")[0]
    cases = json.loads(data)["cases"]
    start = perf_counter_ns()
    cached = CachedDemo(model)
    setup = (perf_counter_ns() - start) / 1e6
    paths = [("original", model), ("cached", cached)]
    times = {name: [] for name, _ in paths}
    for case in cases:
        items = torch.tensor([case["prefix"]])
        torch.testing.assert_close(model(items)[0], cached(items)[0], atol=0, rtol=0)
    for cycle in range(6):
        for case in cases:
            for name, scorer in (paths if cycle % 2 == 0 else paths[::-1]):
                start = perf_counter_ns()
                top = recommend(scorer, case["prefix"], k=10)
                elapsed = (perf_counter_ns() - start) / 1e6
                if [i for i, _ in top] != case["ordered"][:10]:
                    raise RuntimeError("Recorded recommendation changed")
                times[name].append(round(elapsed, 3))
    print(json.dumps({
        "platform": platform.system(), "python": platform.python_version(),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "warmup_per_path": len(cases), "requests_per_path": len(times["original"]),
        "k": 10, "batch_size": 1, "candidates": model.n_node, "cache_build_ms": round(setup, 3),
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **{name: summary(t) for name, t in times.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
