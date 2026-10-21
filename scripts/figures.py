"""Envelope maps of the best-intensity and the most focal montage (exact solution) on the plane through the target."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tisim import analytic as A  # noqa: E402
import run_ti as R  # noqa: E402


def main():
    s = json.load(open(ROOT / "results" / "summary.json"))
    el = np.array(s["electrodes"])
    S = A.Sphere(R.RADII, R.SIG_A, R.ALPHA, 400)
    g = np.linspace(-0.079, 0.079, 161)
    X, Z = np.meshgrid(g, g)
    pts = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
    inside = np.linalg.norm(pts, axis=1) < 0.0795
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for a, key, title in ((ax[0], "best_intensity", "strongest at the target"),
                          (ax[1], "best_focal_within_80pct", "most focal (>= 80 % of strongest)")):
        (p, q), (r, t) = s["A_ITIS_V4.1"][key]["pairs"]
        E1 = S.field_pair(pts[inside], el[p], el[q], R.I)[1]
        E2 = S.field_pair(pts[inside], el[r], el[t], R.I)[1]
        am = np.full(len(pts), np.nan)
        am[inside] = A.ti_envelope(E1, E2)
        im = a.pcolormesh(1e3 * X, 1e3 * Z, am.reshape(X.shape), cmap="jet", shading="auto", vmax=np.nanpercentile(am, 99.5))
        a.plot(1e3 * R.TARGET[0], 1e3 * R.TARGET[2], "w+", ms=14, mew=2)
        a.set_aspect("equal"); a.set_title(title, fontsize=10); a.set_xlabel("x (mm)"); a.set_ylabel("z (mm)")
        plt.colorbar(im, ax=a, label="max envelope amplitude (V/m)")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "envelope_maps.png", dpi=150)


if __name__ == "__main__":
    main()
