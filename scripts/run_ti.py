"""Temporal interference (TI) in a four-shell head: FEM verification, montage search for a deep target, FEM check of
the chosen montage, and the effect of the tissue conductivities. Writes results/summary.json and figures/.

Head: brain 80 mm, CSF to 82 mm, skull to 87 mm, scalp to 92 mm (illustrative adult radii). Conductivities, set A:
brain 0.3746 and skull (cortical bone) 0.0063 S/m from the IT'IS tissue database V4.1; CSF 1.654 and scalp
0.465 S/m (Wagner et al. 2004, as used by SimNIBS). Set B: the SimNIBS defaults (grey matter 0.275, CSF 1.654,
skull 0.01, scalp 0.465 S/m). Electrodes: round caps of 6 deg half-angle (9.6 mm radius), 1 mA per pair.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tisim import analytic as A  # noqa: E402

RADII = [0.080, 0.082, 0.087, 0.092]
SIG_A = [0.3746, 1.654, 0.0063, 0.465]
SIG_B = [0.275, 1.654, 0.01, 0.465]
ALPHA = np.radians(6.0)
I = 1e-3
TARGET = np.array([0.020, 0.0, 0.030])            # 36 mm from the centre, 44 mm below the brain surface


def unit(th, ph):
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def electrodes():
    pos = [unit(0, 0)]
    for th, n in ((20, 6), (40, 9), (60, 10), (85, 10)):
        for k in range(n):
            pos.append(unit(np.radians(th), 2 * np.pi * k / n))
    return np.array(pos)


def cortex_points(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(4 * n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    v = v[v[:, 2] > -0.25][:n]
    r = 0.075 + 0.004 * rng.random(len(v))
    return v * r[:, None]


def lead_fields(S, el, pts):
    """E field per unit current from electrode e to the reference electrode 0, at pts."""
    return np.stack([S.field_pair(pts, el[e], el[0], 1.0)[1] if e else np.zeros((len(pts), 3)) for e in range(len(el))])


def search(S, el):
    LT = lead_fields(S, el, TARGET[None])[:, 0]                     # (n_el, 3)
    combos = []
    for a, b, c, d in itertools.combinations(range(len(el)), 4):
        combos += [(a, b, c, d), (a, c, b, d), (a, d, b, c)]
    C = np.array(combos)
    E1 = I * (LT[C[:, 0]] - LT[C[:, 1]])
    E2 = I * (LT[C[:, 2]] - LT[C[:, 3]])
    am_t = A.ti_envelope(E1, E2)
    order = np.argsort(-am_t)
    cx = cortex_points()
    LC = lead_fields(S, el, cx)
    rows = []
    for j in order[:300]:
        a, b, c, d = C[j]
        am_c = A.ti_envelope(I * (LC[a] - LC[b]), I * (LC[c] - LC[d]))
        rows.append(dict(pairs=[[int(a), int(b)], [int(c), int(d)]], am_target=float(am_t[j]),
                         am_cortex_p99=float(np.percentile(am_c, 99)), am_cortex_median=float(np.median(am_c)),
                         focality=float(am_t[j] / np.percentile(am_c, 99))))
    best_int = rows[0]
    strong = [r for r in rows if r["am_target"] >= 0.8 * best_int["am_target"]]
    best_foc = max(strong, key=lambda r: r["focality"])
    # conventional reference: two pairs straight across the head over the target (opposite azimuths)
    return dict(n_montages=len(C), best_intensity=best_int, best_focal_within_80pct=best_foc,
                am_target_quantiles=[float(np.percentile(am_t, q)) for q in (50, 90, 99)])


def fem_checks(sig, montage, el, levels):
    from tisim import fem as F
    out = []
    rng = np.random.default_rng(1)
    P = rng.normal(size=(400, 3))
    P = P / np.linalg.norm(P, axis=1)[:, None] * 0.075 * rng.random(400)[:, None] ** (1 / 3)
    S = A.Sphere(RADII, sig, ALPHA, 500)
    (a, b), (c, d) = montage
    E1a = S.field_pair(P, el[a], el[b], I)[1]
    E2a = S.field_pair(P, el[c], el[d], I)[1]
    amt_a = float(A.ti_envelope(S.field_pair(TARGET[None], el[a], el[b], I)[1], S.field_pair(TARGET[None], el[c], el[d], I)[1])[0])
    for hs, hc in levels:
        t0 = time.time()
        m, ct, ft = F.build_mesh(RADII, hs, hc)
        H = F.Head(m, ct, ft, sig, RADII[-1], ALPHA)
        _, Ef1 = H.solve_pair(el[a], el[b], I)
        it1 = H.iterations
        _, Ef2 = H.solve_pair(el[c], el[d], I)
        e1 = H.probe(Ef1, P)
        e2 = H.probe(Ef2, P)
        t1 = H.probe(Ef1, TARGET[None])
        t2 = H.probe(Ef2, TARGET[None])
        amt_f = float(A.ti_envelope(t1, t2)[0])
        am_f, am_a = A.ti_envelope(e1, e2), A.ti_envelope(E1a, E2a)
        out.append(dict(h_shell_mm=1e3 * hs, h_core_mm=1e3 * hc, dofs=int(H.V.dofmap.index_map.size_global),
                        cells=int(m.topology.index_map(3).size_local), cg_iterations=int(it1),
                        rel_l2_E1=float(np.linalg.norm(e1 - E1a) / np.linalg.norm(E1a)),
                        rel_l2_E2=float(np.linalg.norm(e2 - E2a) / np.linalg.norm(E2a)),
                        rel_l2_envelope=float(np.linalg.norm(am_f - am_a) / np.linalg.norm(am_a)),
                        am_target_fem=amt_f, am_target_exact=amt_a, seconds=time.time() - t0))
        print(json.dumps(out[-1]), flush=True)
    return out


def current_conservation(sig, montage, el, level):
    """Injected vs. extracted current of each electrode pair of the montage on a FEM mesh (coarse by default)."""
    from tisim import fem as F
    m, ct, ft = F.build_mesh(RADII, *level)
    H = F.Head(m, ct, ft, sig, RADII[-1], ALPHA)
    out = dict(h_shell_mm=1e3 * level[0], h_core_mm=1e3 * level[1], nominal_current_A=I)
    for k, (a, b) in enumerate(montage):
        out[f"pair_{k + 1}_{a}_{b}"] = H.electrode_currents(el[a], el[b], I)
    print(json.dumps(out), flush=True)
    return out


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    el = electrodes()
    res = dict(n_electrodes=len(el), electrodes=el.tolist(), target=TARGET.tolist())
    for name, sig in (("A_ITIS_V4.1", SIG_A), ("B_SimNIBS", SIG_B)):
        S = A.Sphere(RADII, sig, ALPHA, 500)
        t0 = time.time()
        res[name] = search(S, el)
        res[name]["search_seconds"] = time.time() - t0
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "am_target_quantiles"}), flush=True)
    # cross-check: the best montage of set A evaluated with set B conductivities
    best = res["A_ITIS_V4.1"]["best_intensity"]["pairs"]
    SB = A.Sphere(RADII, SIG_B, ALPHA, 500)
    (a, b), (c, d) = best
    res["A_montage_under_B"] = float(A.ti_envelope(SB.field_pair(TARGET[None], el[a], el[b], I)[1],
                                                   SB.field_pair(TARGET[None], el[c], el[d], I)[1])[0])
    res["fem"] = fem_checks(SIG_A, best, el, [(0.004, 0.012), (0.0028, 0.0085), (0.002, 0.006)])
    res["fem_current_conservation"] = current_conservation(SIG_A, best, el, (0.004, 0.012))
    (ROOT / "results" / "summary.json").write_text(json.dumps(res, indent=1, default=float))


def add_current_conservation():
    """Add only the current-conservation check to an existing results/summary.json (python run_ti.py --currents)."""
    f = ROOT / "results" / "summary.json"
    res = json.loads(f.read_text())
    res["fem_current_conservation"] = current_conservation(SIG_A, res["A_ITIS_V4.1"]["best_intensity"]["pairs"],
                                                           np.array(res["electrodes"]), (0.004, 0.012))
    f.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    add_current_conservation() if "--currents" in sys.argv else main()
