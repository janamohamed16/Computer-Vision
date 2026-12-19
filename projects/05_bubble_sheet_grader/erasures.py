"""Erased-and-changed answers: find bubbles that were filled and then rubbed out.

    python erasures.py -o outputs/erasures        # needs data/uconn (get_data.py)

A student who changes an answer leaves a ghost: the first bubble is erased but
never perfectly (grey graphite residue, smudges, roughened paper). Graders
care for two reasons: a dark residue can be misread as a second mark (the
question is then wrongly marked "multiple"), and many erasures from wrong to
right on one sheet is a known sign of answer-sheet tampering.

No public scan set labels erasures, so erased bubbles are made from REAL
scanned bubbles: a real filled bubble's ink (its difference from a real empty
bubble) is put back on the empty bubble at 12-45% strength, through an uneven
eraser mask (some spots fully cleaned, some barely touched), slightly blurred
(smudge) and with paper roughness noise. Erasures for training are made from
TRAIN crops and erasures for testing from the separate VALIDATION crops.

The hard part is that real marks can be just as light: checks and crosses
(counted as marked under election rules) have a fill ratio of 0.04-0.29,
exactly the range of a residue, and pen rests (a dot, counted as empty) are
there too. So a bubble is classified into three classes, empty / marked /
erased, by
  * fill band (baseline): grader.py's "faint" band 0.15-0.45 means erased;
  * CNN: the bubble CNN of bubbles.py with three outputs.

Then whole questions are built from the validation crops (5 bubbles each):
an unchanged answer (1 marked + 4 empty, empties may carry pen rests) or a
changed answer (1 marked + 1 erased + 3 empty). The question is flagged
"erased and changed" when one bubble is read as marked and another as erased.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2
import numpy as np

from bubbles import TYPES, fill_ratio, load

CLASSES = ["empty", "marked", "erased"]


def make_erasures(x, yo, n, rng, shifted: bool = False):
    """Erased bubbles from real empty (type 0) and real filled (type 1) crops.
    ``shifted``: a different eraser (finer mask, wider strength range, no
    added roughness, stronger smudge), to test erasures unlike the training ones."""
    empty, filled = x[yo == 0], x[yo == 1]
    out = np.empty((n, *x.shape[1:]), np.uint8)
    H, W = x.shape[1:]
    for k in range(n):
        e = empty[rng.integers(len(empty))].astype(np.float32)
        f = filled[rng.integers(len(filled))].astype(np.float32)
        f = np.roll(f, (rng.integers(-1, 2), rng.integers(-2, 3)), (0, 1))          # small misalignment
        ink = np.clip(e - f, 0, None)                                                # darkness the pencil added
        # uneven eraser: low-frequency random mask, some spots cleaned, some not
        g = (8, 10) if shifted else (4, 5)
        m = cv2.resize(rng.random(g).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        m = np.clip((m - m.min()) / (np.ptp(m) + 1e-6), 0, 1) ** rng.uniform(0.5, 2.0)
        strength = rng.uniform(0.08, 0.6) if shifted else rng.uniform(0.12, 0.45)
        r = e - strength * (0.4 + 0.6 * m) * ink
        r = cv2.GaussianBlur(r, (0, 0), rng.uniform(1.0, 2.0) if shifted else rng.uniform(0.3, 1.2))   # smudge
        if not shifted:
            r += rng.normal(0, rng.uniform(1, 5), r.shape)                          # roughened paper
        out[k] = np.clip(r, 0, 255).astype(np.uint8)
    return out


def three_class(x, yb, yo, rng, n_erased, shifted=False):
    xe = make_erasures(x, yo, n_erased, rng, shifted)
    X = np.concatenate([x, xe])
    Y = np.concatenate([yb, np.full(len(xe), 2)])
    T = np.concatenate([yo, np.full(len(xe), 7)])          # 7 = erased (for per-type reporting)
    return X, Y, T


def train_cnn(x, y, xv, epochs=6, seed=0, log=print):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                        nn.Dropout(0.2), nn.Linear(64, 3))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(x) + 127) // 128))
    T = lambda a: torch.from_numpy(a.astype(np.float32)[:, None] / 255.0)
    for ep in range(epochs):
        net.train()
        t0, idx = time.time(), rng.permutation(len(x))
        for b in range(0, len(idx), 128):
            j = idx[b:b + 128]
            xb = x[j]
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1]
            if rng.random() < 0.5:
                xb = xb[:, ::-1]
            xb = T(np.ascontiguousarray(xb)) * torch.empty(len(j), 1, 1, 1).uniform_(0.85, 1.15)
            loss = nn.functional.cross_entropy(net(xb), torch.from_numpy(y[j]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        log(f"  cnn epoch {ep + 1}: loss {float(loss):.3f} ({time.time() - t0:.0f}s)")
    net.eval()
    with torch.no_grad():
        p = torch.cat([torch.softmax(net(T(xv[b:b + 2048])), 1) for b in range(0, len(xv), 2048)]).numpy()
    return net, p


def band(x):
    fr = fill_ratio(x)
    return np.where(fr >= 0.45, 1, np.where(fr >= 0.15, 2, 0))


def questions(pred, Y, T, rng, n=10000):
    """Flag questions with one bubble read as marked and another read as erased."""
    idx = {c: np.flatnonzero(T == c) for c in range(8)}
    empt = np.concatenate([idx[0], idx[2]])                   # empty + pen rests
    marks = np.concatenate([idx[c] for c in (1, 3, 4, 5, 6)])  # any valid mark
    marks = marks[Y[marks] == 1]
    tp = fp = fn = tn = 0
    for q in range(n):
        changed = q % 2 == 0
        b = [marks[rng.integers(len(marks))]] + list(empt[rng.integers(len(empt), size=3)])
        b.append(idx[7][rng.integers(len(idx[7]))] if changed else empt[rng.integers(len(empt))])
        p = pred[b]
        flag = (p == 1).sum() >= 1 and (p == 2).sum() >= 1
        tp += flag and changed
        fp += flag and not changed
        fn += (not flag) and changed
        tn += (not flag) and not changed
    return {"changed_questions_flagged": tp / (tp + fn), "unchanged_questions_flagged": fp / (fp + tn),
            "flag_precision": tp / max(tp + fp, 1)}


def scores(pred, Y, T):
    names = TYPES + ["erased"]
    return {"accuracy_3class": float((pred == Y).mean()),
            "erased_recall": float((pred[Y == 2] == 2).mean()),
            "erased_precision": float((Y[pred == 2] == 2).mean()) if (pred == 2).any() else 0.0,
            "read_as_erased_by_type": {names[c]: float((pred[T == c] == 2).mean()) for c in range(8) if (T == c).any()},
            "correct_by_type": {names[c]: float((pred[T == c] == Y[T == c]).mean()) for c in range(8) if (T == c).any()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "erasures"))
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x, yb, yo = load("train")
    xv, ybv, yov = load("val")
    X, Y, T = three_class(x, yb, yo, rng, 8000)
    Xv, Yv, Tv = three_class(xv, ybv, yov, rng, 2000)
    Xs, Ys, Ts = three_class(xv, ybv, yov, rng, 2000, shifted=True)
    print(f"train {len(X)} ({(Y == 2).sum()} erased), test {len(Xv)} ({(Yv == 2).sum()} erased)", flush=True)
    res = {}
    pb = band(Xv)
    res["fill band"] = {**scores(pb, Yv, Tv), **questions(pb, Yv, Tv, np.random.default_rng(1))}
    net, P = train_cnn(X, Y, np.concatenate([Xv, Xs]), a.epochs)
    pc, ps = P[:len(Xv)].argmax(1), P[len(Xv):].argmax(1)
    res["CNN"] = {**scores(pc, Yv, Tv), **questions(pc, Yv, Tv, np.random.default_rng(1))}
    pbs = band(Xs)
    res["fill band, different eraser"] = {**scores(pbs, Ys, Ts), **questions(pbs, Ys, Ts, np.random.default_rng(1))}
    res["CNN, different eraser"] = {**scores(ps, Ys, Ts), **questions(ps, Ys, Ts, np.random.default_rng(1))}
    json.dump(res, open(out / "erasures.json", "w"), indent=1)
    md = ["| decider | erased bubbles found | bubbles called erased that are | checks read as erased | crosses read as erased | pen rests read as erased | changed questions flagged | unchanged questions flagged |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        t = r["read_as_erased_by_type"]
        md.append(f"| {k} | {r['erased_recall']:.1%} | {r['erased_precision']:.1%} erased | {t['check']:.1%} | {t['cross']:.1%} | "
                  f"{t['pen rest']:.1%} | {r['changed_questions_flagged']:.1%} | {r['unchanged_questions_flagged']:.1%} |")
    (out / "erasures.md").write_text("\n".join(md) + "\n")
    print(json.dumps(res, indent=1))
    print("\n".join(md))
    # example sheet: real filled, real check, real pen rest, made erasures
    rows = []
    for c in (1, 3, 2, 7):
        ii = np.flatnonzero(Tv == c)[:8]
        rows.append(np.hstack([cv2.copyMakeBorder(Xv[i], 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255) for i in ii]))
    sheet = cv2.resize(np.vstack(rows), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "examples.png"), sheet)


if __name__ == "__main__":
    main()
