"""Recompute published results in a temporary copy. No network or model required."""
from pathlib import Path
import csv
import os
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    raise RuntimeError("Run Python with assertions enabled.")


def rows(name):
    with (root / name).open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def run(command):
    print(command, flush=True)
    subprocess.run([sys.executable, "-B", *command.split()], cwd=root,
                   check=True, stdout=subprocess.DEVNULL)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for directory in ("sorter", "review", "timing", "shuttle"):
        shutil.copytree(Path(__file__).resolve().parent / directory, root / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "fits", "*adapters", "timefits"))
    sys.path.insert(0, str(root / "sorter"))
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from verify_stream import independent_score

    results = {}
    for r in rows("sorter/table1.csv"):
        scores = independent_score("test", r["pred"])
        counts = results.setdefault(r["name"], {})
        assert r["seed"] not in counts
        counts[r["seed"]] = scores
    assert len(results) == 10
    for name, group in results.items():
        assert sorted(group) == ["1951", "2423", "3613"]
        by_branch = [sum(x) for x in zip(*(s["timely"] for s in group.values()))]
        all_five = [group[k]["timely_all"] for k in sorted(group)]
        print(name, by_branch, sum(by_branch), all_five)
        if name == "shuffle":
            assert sum(by_branch) == 5384 and all_five == [278, 303, 282]

    for cmd in ("review/history.py", "review/held.py score", "review/localize.py",
                "review/price.py score", "review/frontier.py", "review/cache_score.py",
                "review/waittest.py", "review/waitpairs.py", "timing/score.py",
                "timing/verify.py", "shuttle/speed.py", "shuttle/score.py",
                "shuttle/messages.py", "sorter/factor.py"):
        run(cmd)

    counts = {r["arm"]: int(r["all8"]) for r in rows("review/location.csv") if r["width"] == "80"}
    assert counts == dict(triplet=638, change=1038, foil=2340, square=2293)
    peaks = rows("review/weighted.csv")
    assert len(peaks) == 10 and all(r["prediction"] == r["observed_peak"] for r in peaks)
    pairs = [r for r in rows("review/timedirection.csv") if r["width"] == "80" and r["seed"] != "0"]
    assert [sum(int(r[k]) for r in pairs) for k in ("both", "reverse")] == [11911, 60]
    timing = [r for r in rows("timing/summary.csv") if r["width"] == "80" and r["seed"] != "0"]
    assert len(timing) == 9 and sum(int(r["correct"]) for r in timing) == 79157
    for arm, target in [("h1", 240), ("h0", 572)]:
        group = [r for r in rows("shuttle/scores.csv") if r["width"] == "80" and r["arm"] == arm]
        assert len(group) == 3 and sum(int(r["all8"]) for r in group) == target
    transfer = {r["arm"]: int(r["both"]) for r in rows("sorter/factor_counts.csv") if r["setting"] == "both"}
    assert transfer == dict(warm=105, repeat=111, separate=500)
    print("Eight reviews:", counts, " | matched peaks:", len(peaks), " | composition:", transfer)

