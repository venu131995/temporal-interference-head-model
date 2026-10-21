"""Exact quasi-static potential in a layered conducting sphere driven through circular scalp electrodes.

Shell k (r_{k-1} < r < r_k, conductivity s_k) carries phi = sum_n (A_n^k r^n + B_n^k r^-(n+1)) P_n(cos gamma), where
gamma is the angle to the electrode axis. The innermost shell has B = 0; phi and s dphi/dr are continuous at each
interface; at the outer radius s_K dphi/dr equals the injected current density j(gamma). For a cap of half-angle a
with uniform density J0 = I / (2 pi R^2 (1 - cos a)), the Legendre coefficients are
j_n = J0 (P_{n-1}(cos a) - P_{n+1}(cos a)) / 2 for n >= 1 (n = 0 carries the net current and cancels for a pair).
"""
import numpy as np
from scipy.special import eval_legendre


def shell_coeffs(radii, sigma, nmax):
    """For each n, the (A, B) per shell for a unit outer flux coefficient (s_K dphi_n/dr = 1 at R)."""
    K = len(radii)
    out = np.zeros((nmax + 1, K, 2))
    for n in range(1, nmax + 1):
        m = 2 * K - 1
        M = np.zeros((m, m))
        rhs = np.zeros(m)
        idx = lambda k, w: 0 if k == 0 else 1 + 2 * (k - 1) + w  # noqa: E731  (shell 0 has only A)
        row = 0
        for k in range(K - 1):
            r = radii[k]
            # continuity of phi
            M[row, idx(k, 0)] += r ** n
            if k > 0:
                M[row, idx(k, 1)] += r ** (-n - 1)
            M[row, idx(k + 1, 0)] -= r ** n
            M[row, idx(k + 1, 1)] -= r ** (-n - 1)
            row += 1
            # continuity of normal current
            M[row, idx(k, 0)] += sigma[k] * n * r ** (n - 1)
            if k > 0:
                M[row, idx(k, 1)] += sigma[k] * (-n - 1) * r ** (-n - 2)
            M[row, idx(k + 1, 0)] -= sigma[k + 1] * n * r ** (n - 1)
            M[row, idx(k + 1, 1)] -= sigma[k + 1] * (-n - 1) * r ** (-n - 2)
            row += 1
        R = radii[-1]
        k = K - 1
        M[row, idx(k, 0)] = sigma[k] * n * R ** (n - 1)
        if k > 0:
            M[row, idx(k, 1)] = sigma[k] * (-n - 1) * R ** (-n - 2)
        rhs[row] = 1.0
        x = np.linalg.solve(M, rhs)
        out[n, 0, 0] = x[0]
        for kk in range(1, K):
            out[n, kk] = x[idx(kk, 0)], x[idx(kk, 1)]
    return out


def cap_coeffs(I, R, alpha, nmax):
    c = np.cos(alpha)
    J0 = I / (2 * np.pi * R ** 2 * (1 - c))
    n = np.arange(nmax + 1)
    jn = np.zeros(nmax + 1)
    jn[1:] = J0 * (eval_legendre(n[1:] - 1, c) - eval_legendre(n[1:] + 1, c)) / 2.0
    return jn


class Sphere:
    def __init__(self, radii, sigma, alpha, nmax=300):
        self.radii, self.sigma, self.alpha, self.nmax = np.asarray(radii, float), np.asarray(sigma, float), alpha, nmax
        # work in r' = r / R (so r'^n and r'^-(n+1) stay finite for n of a few hundred): s dphi/dr' = R j at r' = 1
        self.R = self.radii[-1]
        self.rn = self.radii / self.R
        self.C = shell_coeffs(self.rn, self.sigma, nmax)
        self.jn_unit = self.R * cap_coeffs(1.0, self.R, alpha, nmax)

    def _radial(self, r):
        """phi_n(r) and dphi_n/dr per unit outer flux, for points r (shape (p,)) -> (p, nmax+1) arrays."""
        r = r / self.R
        k = np.searchsorted(self.rn, r, side="left").clip(0, len(self.rn) - 1)
        n = np.arange(self.nmax + 1)[None, :]
        A = self.C[:, :, 0].T[k]
        B = self.C[:, :, 1].T[k]
        rr = r[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = A * rr ** n + B * rr ** (-n - 1)
            df = A * n * rr ** (n - 1) + B * (-n - 1) * rr ** (-n - 2)
        f[:, 0] = 0.0
        df[:, 0] = 0.0
        return np.nan_to_num(f, posinf=0.0, neginf=0.0), np.nan_to_num(df, posinf=0.0, neginf=0.0) / self.R

    def field_single(self, pts, e, I=1.0):
        """Potential and E field at pts (p, 3) for current I injected through the cap centred on unit vector e (the
        n = 0 term, a uniform potential offset, is dropped: only pairs are physical)."""
        r = np.linalg.norm(pts, axis=1)
        rh = pts / r[:, None]
        mu = np.clip(rh @ e, -1, 1)
        f, df = self._radial(r)
        jn = I * self.jn_unit
        n = np.arange(self.nmax + 1)
        P = np.array([eval_legendre(n_, mu) for n_ in n]).T                     # (p, N)
        # dP_n/dmu by the recurrence (1 - mu^2) P_n' = n (P_{n-1} - mu P_n)
        Pm1 = np.hstack([np.zeros((len(mu), 1)), P[:, :-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            dP = n * (Pm1 - mu[:, None] * P) / (1 - mu[:, None] ** 2)
        dP = np.nan_to_num(dP)
        phi = (f * P) @ jn
        dphidr = (df * P) @ jn
        dphidmu = (f * dP) @ jn
        grad = dphidr[:, None] * rh + (dphidmu / r)[:, None] * (e[None, :] - mu[:, None] * rh)
        return phi, -grad

    def field_pair(self, pts, e_plus, e_minus, I=1.0):
        p1, E1 = self.field_single(pts, e_plus, I)
        p2, E2 = self.field_single(pts, e_minus, -I)
        return p1 + p2, E1 + E2


def ti_envelope(E1, E2):
    """Maximum amplitude of the envelope modulation over all directions (Grossman et al. 2017, Cell 169, 1029)."""
    a, b = E1.copy(), E2.copy()
    swap = np.linalg.norm(b, axis=1) > np.linalg.norm(a, axis=1)
    a[swap], b[swap] = E2[swap], E1[swap]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    dot = np.sum(a * b, axis=1)
    b = np.where((dot < 0)[:, None], -b, b)                                   # use the acute angle
    cos = np.abs(dot) / np.maximum(na * nb, 1e-30)
    d = a - b
    cross = np.linalg.norm(np.cross(b, d), axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-30)
    return np.where(nb <= na * cos * (1 + 1e-12), 2 * nb, 2 * cross)
