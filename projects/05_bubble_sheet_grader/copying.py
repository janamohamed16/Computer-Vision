"""Answer-copying detection between students, tested on real exam answers.

    python copying.py --get-data                 # SAT12 answers -> data/sat12.csv
    python copying.py -o outputs/copying         # inject copiers, measure detection
    python copying.py --answers scores.csv ...   # your own grader output (one row per student)

Statistic (a generalised binomial test in the spirit of the omega index,
Wollack 1997): for a suspected copier C and source S, the number of items on
which C picked the SAME option as S is compared with what is expected if C
answered independently. The expectation uses how students of C's ability
answer each item: P(option | item, score group of C), estimated from the whole
class. Matching on a hard item's popular wrong answer is very unusual for an
independent student and weighs a lot; matching the right answer on an easy
item weighs almost nothing. z = (matches - expected) / sd, with
sd = sqrt(sum p (1 - p)).

Data: SAT12 (R package mirt, Chalmers 2012): the real chosen options of 600
students on a 32-item multiple-choice science test (5 options, 8 = omitted).
There are no known copiers in it, so copiers are inserted: a student is
picked as copier, another as source, and a fraction of the copier's answers
(20% to 70% of the items) is replaced by the source's. Each run inserts 30
copiers into the 600 students; the detection threshold is chosen so that
about 1 in 1,000 innocent pairs would be flagged (Bonferroni-like), and
every directed pair (C, S) is tested. Repeated over 20 random runs.

Baseline: the raw number of identical answers (what a teacher would count by
hand), with its threshold set for the same false-positive rate.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# answer key of SAT12 (mirt documentation)
SAT12_KEY = [1, 4, 5, 2, 3, 1, 2, 1, 3, 1, 2, 4, 2, 1, 5, 3, 4, 4, 1, 4, 3, 3, 4, 1, 3, 5, 1, 3, 1, 5, 4, 5]
MIRT = "https://cran.r-project.org/src/contrib/mirt_1.49.tar.gz"


def get_data(out: Path) -> None:
    import pyreadr
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(MIRT).read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        f = t.extractfile("mirt/data/SAT12.RData").read()
    tmp = out.parent / "SAT12.RData"
    tmp.write_bytes(f)
    d = list(pyreadr.read_r(str(tmp)).values())[0]
    d.to_csv(out, index=False)
    tmp.unlink()
    print(f"{d.shape[0]} students x {d.shape[1]} items -> {out}")


def option_probs(A: np.ndarray, key, groups: int = 5, n_opt: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """P[g, item, option] with add-one smoothing; group of each student by total score."""
    score = (A == np.asarray(key)).sum(1)
    edges = np.quantile(score, np.linspace(0, 1, groups + 1)[1:-1])
    g = np.searchsorted(edges, score, side="right")
    P = np.ones((groups, A.shape[1], n_opt))
    for k in range(groups):
        for i in range(A.shape[1]):
            np.add.at(P[k, i], A[g == k, i], 1)
    return P / P.sum(2, keepdims=True), g


def pair_z(A: np.ndarray, key) -> tuple[np.ndarray, np.ndarray]:
    """z[c, s] for every directed pair, and the raw identical-answer count."""
    P, g = option_probs(A, key)
    n = len(A)
    # p[c, s] summed over items: probability that c (group g[c]) picks s's option
    pc = P[g][:, np.arange(A.shape[1])]               # (n, items, options)
    exp = np.zeros((n, n))
    var = np.zeros((n, n))
    for i in range(A.shape[1]):
        p = pc[:, i, :][:, A[:, i]]                    # (c, s): P(c picks s's answer on item i)
        exp += p
        var += p * (1 - p)
    same = (A[:, None, :] == A[None, :, :]).sum(2).astype(float)
    z = (same - exp) / np.sqrt(np.maximum(var, 1e-9))
    np.fill_diagonal(z, -np.inf)
    np.fill_diagonal(same, -np.inf)
    return z, same


def inject(A, rng, n_copiers: int, frac: float):
    A = A.copy()
    n, m = A.shape
    who = rng.choice(n, 2 * n_copiers, replace=False)
    pairs = list(zip(who[:n_copiers], who[n_copiers:]))
    for c, s in pairs:
        items = rng.choice(m, int(round(frac * m)), replace=False)
        A[c, items] = A[s, items]
    return A, pairs


def evaluate(A0, key, runs: int = 20, n_copiers: int = 30, fpr: float = 1e-3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    # thresholds from the clean class (no inserted copiers)
    z0, s0 = pair_z(A0, key)
    off = ~np.eye(len(A0), dtype=bool)
    if fpr > 0:
        tz = float(np.quantile(z0[off], 1 - fpr))
        ts = float(np.quantile(s0[off], 1 - fpr))
    else:   # strict: above every pair of the clean class (about 1 false flag per class or fewer)
        tz, ts = float(z0[off].max()), float(s0[off].max())
    res = {"students": int(len(A0)), "items": int(A0.shape[1]), "target_fpr_per_pair": fpr,
           "threshold_z": tz, "threshold_identical": ts, "by_copy_fraction": {}}
    for frac in (0.2, 0.3, 0.5, 0.7):
        det_z, det_s, fp_z, fp_s, top1 = [], [], [], [], []
        for _ in range(runs):
            A, pairs = inject(A0, rng, n_copiers, frac)
            z, same = pair_z(A, key)
            truth = np.zeros_like(off)
            for c, s in pairs:
                truth[c, s] = truth[s, c] = True        # copying is symmetric for the match count
            for c, s in pairs:
                det_z.append(max(z[c, s], z[s, c]) > tz)
                det_s.append(same[c, s] > ts)
                top1.append(int(np.argmax(z[c])) == s or int(np.argmax(z[s])) == c)
            fp_z.append(((z > tz) & off & ~truth).sum() / (off & ~truth).sum())
            fp_s.append(((same > ts) & off & ~truth).sum() / (off & ~truth).sum())
        res["by_copy_fraction"][f"{int(frac * 100)}%"] = {
            "detected_z": float(np.mean(det_z)), "detected_identical": float(np.mean(det_s)),
            "source_ranked_first_z": float(np.mean(top1)),
            "false_flag_rate_z": float(np.mean(fp_z)), "false_flag_rate_identical": float(np.mean(fp_s)),
            "false_flags_per_class_z": float(np.mean(fp_z) * off.sum() / 2)}
    return res


def figure(A0, key, out: Path, seed: int = 1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    A, pairs = inject(A0, rng, 30, 0.3)
    z, _ = pair_z(A, key)
    off = ~np.eye(len(A), dtype=bool)
    bad = np.zeros_like(off)
    for c, s in pairs:
        bad[c, s] = bad[s, c] = True
    zz = np.maximum(z, z.T)
    iu = np.triu_indices(len(A), 1)
    clean, cop = zz[iu][~bad[iu]], zz[iu][bad[iu]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(clean, bins=80, density=True, alpha=0.7, label=f"independent pairs ({len(clean):,})")
    ax.hist(cop, bins=20, density=True, alpha=0.7, label="copier-source pairs (30% copied)")
    ax.axvline(np.quantile(pair_z(A0, key)[0][off], 1 - 1e-3), color="r", ls="--", label="threshold (1 in 1,000)")
    ax.set_xlabel("copying index z")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "copying_index.png", dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--get-data", action="store_true")
    ap.add_argument("--data", default=str(HERE / "data" / "sat12.csv"))
    ap.add_argument("--answers", help="your own answers: CSV, one row per student, one column per item (option numbers)")
    ap.add_argument("--key", help="answer key for --answers, e.g. 1,4,5,2,...")
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "copying"))
    a = ap.parse_args(argv)
    if a.get_data:
        get_data(Path(a.data))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.answers:
        A = np.loadtxt(a.answers, delimiter=",", skiprows=1, dtype=int)
        key = [int(x) for x in a.key.split(",")]
        z, same = pair_z(A, key)
        i, j = np.unravel_index(np.argsort(-z, axis=None)[:20], z.shape)
        for c, s in zip(i, j):
            print(f"student {c} vs {s}: z = {z[c, s]:.1f}, identical answers {int(same[c, s])}")
        return
    A0 = np.loadtxt(a.data, delimiter=",", skiprows=1, dtype=int)
    allres = {"screening (1 in 1,000 pairs)": evaluate(A0, SAT12_KEY, fpr=1e-3),
              "strict (above every pair of the real class)": evaluate(A0, SAT12_KEY, fpr=0)}
    json.dump(allres, open(out / "copying.json", "w"), indent=1)
    md = ["| threshold | answers copied | caught: copying index | caught: identical-answer count | true source ranked first | innocent pairs flagged per 600 students |",
          "|---|---|---|---|---|---|"]
    for name, res in allres.items():
        for k, r in res["by_copy_fraction"].items():
            md.append(f"| {name} | {k} of {res['items']} | {r['detected_z']:.0%} | {r['detected_identical']:.0%} | "
                      f"{r['source_ranked_first_z']:.0%} | {r['false_flags_per_class_z']:.1f} |")
    res = allres
    (out / "copying.md").write_text("\n".join(md) + "\n")
    figure(A0, SAT12_KEY, out)
    print(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
