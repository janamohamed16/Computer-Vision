"""Landmark & Campus Panorama Stitcher (Project 3).

From-scratch N-image stitching (no cv2.Stitcher):

    SIFT/ORB features -> kNN matching + Lowe ratio test -> RANSAC homography
    -> automatic image ordering (maximum spanning tree of pairwise inliers)
    -> homographies chained to a central reference image -> inverse warping
    -> feather or multi-band (Laplacian pyramid) blending

Usage:
    python stitch.py photos/ -o panorama.jpg --blend multiband
    python stitch.py a.jpg b.jpg c.jpg --features orb --blend feather
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.io import imread, imwrite, list_images, resize_max


@dataclass
class Features:
    kps: np.ndarray        # (N, 2) keypoint coordinates
    desc: np.ndarray


@dataclass
class PairMatch:
    i: int
    j: int
    H: np.ndarray          # maps points of image j into image i
    inliers: int
    matches: int


def detect(img: np.ndarray, method: str = "sift", n: int = 4000) -> Features:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.SIFT_create(nfeatures=n) if method == "sift" else cv2.ORB_create(nfeatures=n)
    kps, desc = det.detectAndCompute(gray, None)
    pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    return Features(pts, desc)


def match(fa: Features, fb: Features, method: str = "sift", ratio: float = 0.75
          ) -> np.ndarray:
    """Lowe ratio-test matches as (K, 2) index pairs (a_idx, b_idx)."""
    if fa.desc is None or fb.desc is None or len(fa.desc) < 2 or len(fb.desc) < 2:
        return np.empty((0, 2), int)
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(fa.desc, fb.desc, k=2)
    good = [(m.queryIdx, m.trainIdx) for pair in knn if len(pair) == 2
            for m, n in [pair] if m.distance < ratio * n.distance]
    return np.array(good, int).reshape(-1, 2)


def pair_homography(fa: Features, fb: Features, method: str = "sift",
                    ratio: float = 0.75, reproj: float = 4.0) -> tuple[np.ndarray | None, int, int]:
    """Homography mapping image b into image a, with inlier count."""
    m = match(fa, fb, method, ratio)
    if len(m) < 8:
        return None, 0, len(m)
    H, mask = cv2.findHomography(fb.kps[m[:, 1]], fa.kps[m[:, 0]], cv2.RANSAC, reproj)
    if H is None:
        return None, 0, len(m)
    return H, int(mask.sum()), len(m)


def pairwise(feats: list[Features], method: str, min_inliers: int = 20) -> list[PairMatch]:
    out = []
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            H, inl, nm = pair_homography(feats[i], feats[j], method)
            # Brown & Lowe style verification: inliers must be a decent share of matches
            if H is not None and inl >= min_inliers and inl > 8 + 0.3 * nm:
                out.append(PairMatch(i, j, H, inl, nm))
    return out


def spanning_tree(n: int, pairs: list[PairMatch]) -> tuple[int, dict[int, np.ndarray], list]:
    """Automatic ordering: maximum spanning tree over inlier counts.

    Returns (reference index, {image: H to reference}, tree edges). The
    reference is the tree's most central node, which minimises distortion.
    """
    edges = sorted(pairs, key=lambda p: -p.inliers)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj: dict[int, list[tuple[int, np.ndarray]]] = {k: [] for k in range(n)}
    tree = []
    for p in edges:
        ri, rj = find(p.i), find(p.j)
        if ri != rj:
            parent[ri] = rj
            adj[p.i].append((p.j, p.H))                  # j -> i
            adj[p.j].append((p.i, np.linalg.inv(p.H)))   # i -> j
            tree.append((p.i, p.j, p.inliers))

    def bfs(root):
        Hs, depth, queue = {root: np.eye(3)}, {root: 0}, [root]
        while queue:
            u = queue.pop(0)
            for v, H_vu in adj[u]:     # H_vu maps v into u
                if v not in Hs:
                    Hs[v] = Hs[u] @ H_vu
                    depth[v] = depth[u] + 1
                    queue.append(v)
        return Hs, depth

    # choose the root that reaches the biggest component with the smallest max depth
    best = None
    for r in range(n):
        Hs, depth = bfs(r)
        key = (-len(Hs), max(depth.values()))
        if best is None or key < best[0]:
            best = (key, r, Hs)
    _, ref, Hs = best
    return ref, Hs, tree


def linear_order(tree: list, ref: int, n: int) -> list[int]:
    """For a strip panorama the tree is a path; return images left-to-right-ish."""
    deg = {k: 0 for k in range(n)}
    adj = {k: [] for k in range(n)}
    for i, j, _ in tree:
        deg[i] += 1; deg[j] += 1
        adj[i].append(j); adj[j].append(i)
    ends = [k for k, d in deg.items() if d == 1]
    if not ends:
        return [ref]
    order, seen, cur = [], set(), ends[0]
    while cur is not None:
        order.append(cur); seen.add(cur)
        nxt = [v for v in adj[cur] if v not in seen]
        cur = nxt[0] if nxt else None
    return order


def canvas_bounds(imgs: list[np.ndarray], Hs: dict[int, np.ndarray]):
    pts = []
    for k, H in Hs.items():
        h, w = imgs[k].shape[:2]
        c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
        pts.append(cv2.perspectiveTransform(c, H).reshape(-1, 2))
    pts = np.concatenate(pts)
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    return x0, y0, x1 - x0, y1 - y0


def feather_weight(h: int, w: int) -> np.ndarray:
    """Weight = distance to the image border (1 in the centre, 0 at edges)."""
    m = np.zeros((h, w), np.uint8)
    m[1:-1, 1:-1] = 255
    d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    return (d / max(d.max(), 1)).astype(np.float32)


def warp_all(imgs, Hs, max_pixels: int = 40_000_000):
    x0, y0, W, H = canvas_bounds(imgs, Hs)
    if W * H > max_pixels:
        raise RuntimeError(f"panorama canvas {W}x{H} too large; homographies are likely degenerate")
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warped, weights = [], []
    for k in sorted(Hs):
        M = T @ Hs[k]
        h, w = imgs[k].shape[:2]
        # inverse warping: warpPerspective samples the source for every output pixel
        warped.append(cv2.warpPerspective(imgs[k], M, (W, H), flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT))
        weights.append(cv2.warpPerspective(feather_weight(h, w), M, (W, H), flags=cv2.INTER_LINEAR))
    return warped, weights


def blend_feather(warped, weights) -> np.ndarray:
    acc = np.zeros(warped[0].shape, np.float32)
    wsum = np.zeros(warped[0].shape[:2], np.float32)
    for im, w in zip(warped, weights):
        acc += im.astype(np.float32) * w[..., None]
        wsum += w
    return np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)


def _gauss_pyr(img, levels):
    p = [img]
    for _ in range(levels):
        p.append(cv2.pyrDown(p[-1]))
    return p


def _lap_pyr(img, levels):
    g = _gauss_pyr(img, levels)
    lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(levels)]
    return lap + [g[-1]]


def blend_multiband(warped, weights, levels: int = 5) -> np.ndarray:
    """Burt & Adelson multi-band blending with winner-take-all seam masks.

    Low frequencies are blended over wide regions, high frequencies across a
    sharp seam: no ghosting of fine detail, no visible exposure step.
    """
    H, W = warped[0].shape[:2]
    levels = max(1, min(levels, int(np.log2(min(H, W))) - 3))
    pad_h = (-H) % (2 ** levels)
    pad_w = (-W) % (2 ** levels)
    stack = np.stack(weights)
    winner = stack.argmax(0)
    covered = stack.max(0) > 0
    out_pyr = None
    wsum_pyr = None
    for k, im in enumerate(warped):
        mask = ((winner == k) & covered).astype(np.float32)
        imf = cv2.copyMakeBorder(im.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        lp = _lap_pyr(imf, levels)
        gm = _gauss_pyr(mask, levels)
        if out_pyr is None:
            out_pyr = [l * g[..., None] for l, g in zip(lp, gm)]
            wsum_pyr = [g.copy() for g in gm]
        else:
            for i in range(levels + 1):
                out_pyr[i] += lp[i] * gm[i][..., None]
                wsum_pyr[i] += gm[i]
    out_pyr = [o / np.maximum(w, 1e-6)[..., None] for o, w in zip(out_pyr, wsum_pyr)]
    img = out_pyr[-1]
    for i in range(levels - 1, -1, -1):
        img = cv2.pyrUp(img, dstsize=(out_pyr[i].shape[1], out_pyr[i].shape[0])) + out_pyr[i]
    img = img[:H, :W]
    img[~covered] = 0
    return np.clip(img, 0, 255).astype(np.uint8)


def crop_valid(pano: np.ndarray) -> np.ndarray:
    """Trim the black border around the panorama's bounding box."""
    m = (pano.max(2) > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return pano
    return pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


@dataclass
class StitchResult:
    panorama: np.ndarray
    reference: int
    order: list[int]
    used: list[int]
    pairs: list[PairMatch]


def stitch(imgs: list[np.ndarray], features: str = "sift", blend: str = "multiband",
           work_side: int = 1200) -> StitchResult:
    if len(imgs) < 2:
        raise ValueError("need at least 2 images")
    imgs = [resize_max(im, work_side)[0] for im in imgs]
    feats = [detect(im, features) for im in imgs]
    pairs = pairwise(feats, features)
    if not pairs:
        raise RuntimeError("no overlapping image pairs found")
    ref, Hs, tree = spanning_tree(len(imgs), pairs)
    warped, weights = warp_all(imgs, Hs)
    pano = blend_multiband(warped, weights) if blend == "multiband" else blend_feather(warped, weights)
    return StitchResult(crop_valid(pano), ref, linear_order(tree, ref, len(imgs)), sorted(Hs), pairs)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files, or one folder")
    ap.add_argument("-o", "--out", default="outputs/panorama.jpg")
    ap.add_argument("--features", choices=["sift", "orb"], default="sift")
    ap.add_argument("--blend", choices=["multiband", "feather"], default="multiband")
    ap.add_argument("--work-side", type=int, default=1200, help="resize longest side before stitching")
    a = ap.parse_args(argv)
    paths = list_images(a.inputs[0]) if len(a.inputs) == 1 else [Path(p) for p in a.inputs]
    res = stitch([imread(p) for p in paths], a.features, a.blend, a.work_side)
    imwrite(a.out, res.panorama)
    names = [paths[k].name for k in res.order]
    print(f"stitched {len(res.used)}/{len(paths)} images, reference = {paths[res.reference].name}")
    print("detected order:", " -> ".join(names))
    print(f"panorama {res.panorama.shape[1]}x{res.panorama.shape[0]} -> {a.out}")


if __name__ == "__main__":
    main()
