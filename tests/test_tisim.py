import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tisim import analytic as A  # noqa: E402

RADII = [0.080, 0.082, 0.087, 0.092]
SIG = [0.3746, 1.654, 0.0063, 0.465]
S = A.Sphere(RADII, SIG, np.radians(6.0), 400)


def test_interface_continuity_of_potential_and_normal_current():
    e = np.array([0, 0, 1.0])
    th = 0.5
    rh = np.array([np.sin(th), 0, np.cos(th)])
    for k, r in enumerate(RADII[:-1]):
        a, Ea = S.field_single(np.array([(r - 1e-7) * rh]), e)
        b, Eb = S.field_single(np.array([(r + 1e-7) * rh]), e)
        assert abs(a[0] - b[0]) < 1e-3 * abs(a[0])
        assert abs(SIG[k] * (Ea[0] @ rh) - SIG[k + 1] * (Eb[0] @ rh)) < 1e-3 * abs(SIG[k] * (Ea[0] @ rh))


def test_pair_flux_matches_injected_density_inside_cap_and_zero_outside():
    ep, em = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    J0 = 1.0 / (2 * np.pi * RADII[-1] ** 2 * (1 - np.cos(np.radians(6.0))))
    for th, target in ((np.radians(2), J0), (np.radians(40), 0.0)):
        p = 0.9199999 * np.array([[np.sin(th), 0, np.cos(th)]]) / 0.92 * 0.92
        p = p / np.linalg.norm(p) * (RADII[-1] - 1e-7)
        _, E = S.field_pair(p, ep, em, 1.0)
        jin = -SIG[-1] * (E[0] @ (p[0] / np.linalg.norm(p[0])))
        assert abs(jin - target) < 0.05 * J0


def test_superposition_and_reciprocity_of_pairs():
    pts = np.array([[0.01, 0.02, 0.03], [-0.03, 0.01, 0.0]])
    a, b, c = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    _, Eab = S.field_pair(pts, a, b)
    _, Ebc = S.field_pair(pts, b, c)
    _, Eac = S.field_pair(pts, a, c)
    assert np.allclose(Eab + Ebc, Eac, rtol=1e-10, atol=1e-12)


def test_ti_envelope_limits():
    E1 = np.array([[1.0, 0, 0]])
    assert np.isclose(A.ti_envelope(E1, 0.5 * E1)[0], 1.0)          # parallel: 2 |E2|
    assert np.isclose(A.ti_envelope(E1, E1)[0], 2.0)
    E2 = np.array([[0, 0.5, 0]])                                      # orthogonal: 2 |E2| (since |E2| < |E1| cos)?
    am = A.ti_envelope(E1, E2)[0]
    d = E1 - E2
    assert np.isclose(am, 2 * np.linalg.norm(np.cross(E2, d)) / np.linalg.norm(d))
    assert np.isclose(A.ti_envelope(E1, -0.5 * E1)[0], 1.0)           # sign of the second field does not matter
