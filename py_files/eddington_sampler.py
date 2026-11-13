"""Conditional Eddington-ratio sampler fit to cosmological-simulation BH particles.

Builds a smooth model of P(lambda_Edd | log10 M, z) from a cloud of BH particles
(BRAHMA, TNG, ...) and samples from it.  The intended consumer is holodeck's
circumbinary-disk (CBD) torque hardening, which currently assumes a single fixed
Eddington fraction `f_edd` for every binary at every step.

lambda_Edd is the *mass-accretion-rate* ratio Mdot / Mdot_Edd (not L/L_Edd),
because CBD torques scale with gas supply.  In BRAHMA/TNG this is
`BH_Mdot / BH_MdotEddington` directly.

Two model paths (choose by inspecting the data first, see the companion notebook):

  model="lognormal"  Conditional log-normal.  Two smooth surfaces mu(logM, z) and
                     log10 sigma(logM, z).  Analytic sampling.  Only valid if the
                     conditional loglam histograms are unimodal.

  model="quantile"   Quantile regression.  One smooth surface per quantile level,
                     inverse-transform sampling.  Robust to skew/bimodality.

Both paths optionally treat a low-lambda floor as *censoring* rather than clipping:
a separate logistic surface models the "active fraction" f_act(logM, z) =
P(lambda > floor), and the shape model is fit only to the above-floor particles.
This matters because sim BH populations are usually dominated by quiescent BHs
piled up many decades below the floor -- clipping them turns that into a huge
delta function that neither a log-normal nor a quantile fit can represent.

Dependencies: numpy + scipy only (no statsmodels / sklearn), so this runs in the
`cosmosims`, `holo311` and `holo-triple` environments alike.

Author: Pranav Satheesh
"""

from __future__ import annotations

import json

import numpy as np

__all__ = ["EddingtonSampler", "PolySurface", "LogisticSurface", "QuantileSurface"]

_LN10 = np.log(10.0)
# E[log10|Z|] for Z ~ N(0,1);  E[ln|Z|] = -(gamma_E + ln 2)/2
_E_LOG10_ABS_Z = -0.6351814227307392 / _LN10

_QUANTILE_LEVELS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _poly_powers(degree):
    """Total-degree 2D polynomial exponent pairs, ordered by increasing degree."""
    return [(i, d - i) for d in range(degree + 1) for i in range(d + 1)]


def _as_1d(*arrays):
    return [np.atleast_1d(np.asarray(a, dtype=float)).ravel() for a in arrays]


def _weighted_lstsq(design, values, weights, ridge):
    """Ridge-regularised weighted least squares.  Intercept is never penalised."""
    sqrt_w = np.sqrt(weights)[:, None]
    a_mat = design * sqrt_w
    b_vec = values * sqrt_w[:, 0]
    n_coef = design.shape[1]
    penalty = np.eye(n_coef) * np.sqrt(ridge * max(len(values), 1))
    penalty[0, 0] = 0.0
    a_aug = np.vstack([a_mat, penalty])
    b_aug = np.concatenate([b_vec, np.zeros(n_coef)])
    coef, *_ = np.linalg.lstsq(a_aug, b_aug, rcond=None)
    return coef


class _Surface:
    """Common standardisation + polynomial design machinery."""

    def __init__(self, degree=2, ridge=1e-6):
        self.degree = int(degree)
        self.ridge = float(ridge)
        self.powers = _poly_powers(self.degree)
        self.coef = None
        self._scale = None  # (x0, xs, y0, ys)

    def _set_scale(self, x, y):
        x0, y0 = float(np.mean(x)), float(np.mean(y))
        xs, ys = float(np.std(x)), float(np.std(y))
        self._scale = (x0, xs if xs > 0 else 1.0, y0, ys if ys > 0 else 1.0)

    def _design(self, x, y):
        x0, xs, y0, ys = self._scale
        xn = (np.asarray(x, dtype=float) - x0) / xs
        yn = (np.asarray(y, dtype=float) - y0) / ys
        cols = [xn ** i * yn ** j for (i, j) in self.powers]
        return np.stack(cols, axis=-1)

    def _linpred(self, x, y):
        return self._design(x, y) @ self.coef

    def to_dict(self):
        return dict(degree=self.degree, ridge=self.ridge,
                    coef=np.asarray(self.coef).tolist(), scale=list(self._scale))

    @classmethod
    def from_dict(cls, dct):
        obj = cls(degree=dct["degree"], ridge=dct["ridge"])
        obj.coef = np.asarray(dct["coef"], dtype=float)
        obj._scale = tuple(dct["scale"])
        return obj


class PolySurface(_Surface):
    """Least-squares 2D polynomial surface."""

    def fit(self, x, y, values, weights=None):
        x, y, values = _as_1d(x, y, values)
        weights = np.ones_like(values) if weights is None else np.atleast_1d(weights).astype(float).ravel()
        self._set_scale(x, y)
        self.coef = _weighted_lstsq(self._design(x, y), values, weights, self.ridge)
        return self

    def __call__(self, x, y):
        return self._linpred(x, y)


class LogisticSurface(_Surface):
    """Logistic regression on a 2D polynomial basis, fit by IRLS.

    Used for the active fraction f_act(logM, z) = P(lambda > floor).
    """

    def fit(self, x, y, labels, weights=None, max_iter=100, tol=1e-7):
        """Damped Newton / IRLS with backtracking.

        Undamped IRLS diverges here: sim BH populations are close to separable in
        (logM, z) -- e.g. essentially every low-mass high-z BH is active -- which
        sends the coefficients to +-inf.  The line search keeps it stable, and the
        ridge keeps the separable corners finite.
        """
        x, y, labels = _as_1d(x, y, labels)
        weights = np.ones_like(labels) if weights is None else np.atleast_1d(weights).astype(float).ravel()
        self._set_scale(x, y)
        design = self._design(x, y)
        n_coef = design.shape[1]

        ridge_mat = np.eye(n_coef) * self.ridge * max(len(labels), 1)
        ridge_mat[0, 0] = 0.0

        def nll(coef):
            eta = np.clip(design @ coef, -60, 60)
            ll = np.sum(weights * (labels * eta - np.logaddexp(0.0, eta)))
            return -ll + 0.5 * coef @ ridge_mat @ coef

        coef = np.zeros(n_coef)
        frac = np.clip(np.average(labels, weights=weights), 1e-6, 1 - 1e-6)
        coef[0] = np.log(frac / (1 - frac))
        obj = nll(coef)

        for _ in range(max_iter):
            eta = np.clip(design @ coef, -60, 60)
            prob = 1.0 / (1.0 + np.exp(-eta))
            grad = design.T @ (weights * (labels - prob)) - ridge_mat @ coef
            w_irls = weights * np.clip(prob * (1 - prob), 1e-9, None)
            hess = (design * w_irls[:, None]).T @ design + ridge_mat
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]

            # backtracking: full Newton step first, halve until the objective drops
            scale = 1.0
            for _ in range(40):
                trial = coef + scale * step
                obj_trial = nll(trial)
                if np.isfinite(obj_trial) and obj_trial <= obj:
                    break
                scale *= 0.5
            else:
                break  # no improving step -> converged (or stuck)

            delta = np.max(np.abs(scale * step))
            coef, obj = trial, obj_trial
            if delta < tol or np.max(np.abs(grad)) < tol * max(len(labels), 1):
                break

        self.coef = coef
        return self

    def __call__(self, x, y):
        return 1.0 / (1.0 + np.exp(-np.clip(self._linpred(x, y), -40, 40)))


class QuantileSurface(_Surface):
    """Polynomial quantile regression by smoothed (Huberised) pinball loss.

    rho_p(r) = (p - 1/2) r + (1/2)|r| ; the |r| term is Huberised so the objective
    is differentiable and can be handed to L-BFGS.  Convex in the coefficients, so
    the smoothing only trades a little bias for reliable convergence.
    """

    def __init__(self, level, degree=2, ridge=1e-6):
        super().__init__(degree=degree, ridge=ridge)
        self.level = float(level)

    def fit(self, x, y, values, weights=None, init=None, eps_frac=(0.5, 0.1, 0.02)):
        from scipy.optimize import minimize

        x, y, values = _as_1d(x, y, values)
        weights = np.ones_like(values) if weights is None else np.atleast_1d(weights).astype(float).ravel()
        weights = weights / np.mean(weights)
        self._set_scale(x, y)
        design = self._design(x, y)
        n_coef = design.shape[1]

        if init is None:
            coef = np.zeros(n_coef)
            coef[0] = np.quantile(values, self.level)
        else:
            coef = np.asarray(init, dtype=float).copy()

        spread = np.std(values)
        spread = spread if spread > 0 else 1.0
        pen = np.full(n_coef, self.ridge * len(values))
        pen[0] = 0.0
        p_shift = self.level - 0.5

        def make_obj(eps):
            def obj(c):
                resid = values - design @ c
                absr = np.abs(resid)
                small = absr <= eps
                huber = np.where(small, resid ** 2 / (2 * eps), absr - eps / 2)
                dhuber = np.where(small, resid / eps, np.sign(resid))
                loss = np.sum(weights * (p_shift * resid + 0.5 * huber))
                grad_r = weights * (p_shift + 0.5 * dhuber)
                grad = -design.T @ grad_r
                loss = loss + 0.5 * np.sum(pen * c ** 2)
                grad = grad + pen * c
                return loss, grad
            return obj

        # continuation: start smooth, sharpen the kink progressively
        for frac in eps_frac:
            res = minimize(make_obj(max(frac * spread, 1e-6)), coef, jac=True,
                           method="L-BFGS-B", options=dict(maxiter=500, ftol=1e-12))
            coef = res.x
        self.coef = coef
        return self

    def __call__(self, x, y):
        return self._linpred(x, y)

    def to_dict(self):
        dct = super().to_dict()
        dct["level"] = self.level
        return dct

    @classmethod
    def from_dict(cls, dct):
        obj = cls(level=dct["level"], degree=dct["degree"], ridge=dct["ridge"])
        obj.coef = np.asarray(dct["coef"], dtype=float)
        obj._scale = tuple(dct["scale"])
        return obj


# ----------------------------------------------------------------------------
# main sampler
# ----------------------------------------------------------------------------

class EddingtonSampler:
    r"""Samples :math:`\lambda_{\rm Edd}` conditional on :math:`(\log_{10} M, z)`.

    Fit to single-BH particles, but *queried* at binary :math:`M_{\rm tot}`, since
    the CBD is fed by the system as a whole and :math:`\dot M_{\rm Edd} \propto
    M_{\rm tot}`.  Queries above the single-BH mass range are extrapolation --
    use :meth:`support_report` to quantify how much.

    Parameters
    ----------
    loglam : (N,) array
        log10(lambda_Edd) of each BH particle.  Pass raw log10 values; the floor
        is applied internally.
    logM : (N,) array
        log10(M_BH / Msun) of each particle.
    z : (N,) array
        Redshift of each particle (per-particle, so snapshots can be pooled).
    model : {"lognormal", "quantile"}
        Which path to fit.  Decide by looking at the conditional histograms first.
    lam_floor : float
        Eddington ratios at or below this are treated as "inactive".
    floor_mode : {"censored", "clip", "none"}
        "censored"  fit a separate active-fraction surface, shape model fit only
                    to particles above the floor.  Recommended.
        "clip"      clamp loglam to the floor and fit everything together (the
                    literal reading of the original spec; biases the shape model
                    when the quiescent population is large).
        "none"      no floor at all; fit the raw distribution.
    degree : int
        Total degree of the polynomial surfaces.  Keep low (2-3): this controls
        how violently the model extrapolates past the single-BH mass range.
    quantile_levels : sequence of float
        Only for model="quantile".
    weights : (N,) array, optional
        Per-particle weights.  Use these if pooling snapshots with uneven spacing
        (e.g. weight by dt) or to downweight over-represented snapshots.
    clip_query : bool
        If True, clamp (logM, z) query points into the fitted range before
        evaluating the surfaces.  Strongly recommended when querying at M_tot.
    """

    def __init__(self, loglam, logM, z, model="quantile", lam_floor=1e-4,
                 floor_mode="censored", degree=2, quantile_levels=_QUANTILE_LEVELS,
                 weights=None, clip_query=True, ridge=1e-6):
        if model not in ("lognormal", "quantile"):
            raise ValueError(f"unknown model {model!r}")
        if floor_mode not in ("censored", "clip", "none"):
            raise ValueError(f"unknown floor_mode {floor_mode!r}")

        loglam, logM, z = _as_1d(loglam, logM, z)
        if not (len(loglam) == len(logM) == len(z)):
            raise ValueError("loglam, logM, z must have the same length")

        finite = np.isfinite(loglam) & np.isfinite(logM) & np.isfinite(z)
        self.n_input = len(loglam)
        self.n_finite = int(finite.sum())

        self.loglam = loglam[finite]
        self.logM = logM[finite]
        self.z = z[finite]
        self.weights = (np.ones(self.n_finite) if weights is None
                        else np.atleast_1d(np.asarray(weights, float)).ravel()[finite])

        self.model = model
        self.lam_floor = float(lam_floor)
        self.loglam_floor = np.log10(self.lam_floor)
        self.floor_mode = floor_mode
        self.degree = int(degree)
        self.ridge = float(ridge)
        self.quantile_levels = np.asarray(quantile_levels, dtype=float)
        self.clip_query = bool(clip_query)

        # fitted-range bookkeeping, used for the extrapolation report
        self.logM_range = (float(self.logM.min()), float(self.logM.max()))
        self.z_range = (float(self.z.min()), float(self.z.max()))

        self.f_active = None
        self.mu_surface = None
        self.logsig_surface = None
        self.q_surfaces = None
        self.fit_info = {}

    # -- fitting ------------------------------------------------------------

    def fit(self, verbose=True):
        """Fit the active-fraction surface (if censoring) and the shape model."""
        above = self.loglam > self.loglam_floor

        if self.floor_mode == "censored":
            self.f_active = LogisticSurface(degree=self.degree, ridge=self.ridge)
            self.f_active.fit(self.logM, self.z, above.astype(float), self.weights)
            sel = above
            fit_loglam = self.loglam[sel]
        elif self.floor_mode == "clip":
            sel = np.ones_like(above)
            fit_loglam = np.maximum(self.loglam, self.loglam_floor)
        else:
            sel = np.ones_like(above)
            fit_loglam = self.loglam

        fit_logM, fit_z, fit_w = self.logM[sel], self.z[sel], self.weights[sel]
        if len(fit_loglam) < 10 * len(_poly_powers(self.degree)):
            raise ValueError(
                f"only {len(fit_loglam)} particles available to fit "
                f"{len(_poly_powers(self.degree))} coefficients -- lower `degree`, "
                f"lower `lam_floor`, or pool more snapshots")

        self.fit_info["n_fit"] = int(len(fit_loglam))
        self.fit_info["active_fraction_global"] = float(np.average(above, weights=self.weights))

        if self.model == "lognormal":
            self._fit_lognormal(fit_logM, fit_z, fit_loglam, fit_w)
        else:
            self._fit_quantile(fit_logM, fit_z, fit_loglam, fit_w)

        if verbose:
            print(self.summary())
        return self

    def _fit_lognormal(self, logM, z, loglam, weights):
        self.mu_surface = PolySurface(self.degree, self.ridge).fit(logM, z, loglam, weights)
        resid = loglam - self.mu_surface(logM, z)
        # E[log10|resid|] = log10(sigma) + E[log10|Z|]  =>  unbiased log-sigma regression
        safe = np.abs(resid) > 0
        log_abs = np.log10(np.abs(resid[safe]))
        self.logsig_surface = PolySurface(self.degree, self.ridge).fit(
            logM[safe], z[safe], log_abs - _E_LOG10_ABS_Z, weights[safe])
        self.fit_info["resid_std"] = float(np.std(resid))

    def _fit_quantile(self, logM, z, loglam, weights):
        from scipy.special import ndtri

        # warm start every level from a global-scatter lognormal guess
        base = PolySurface(self.degree, self.ridge).fit(logM, z, loglam, weights)
        spread = np.std(loglam - base(logM, z))
        self.q_surfaces = []
        for lev in self.quantile_levels:
            init = base.coef.copy()
            init[0] = init[0] + ndtri(lev) * spread
            qs = QuantileSurface(lev, self.degree, self.ridge)
            qs.fit(logM, z, loglam, weights, init=init)
            self.q_surfaces.append(qs)
        # coverage check: what fraction of training points fall below each surface
        cover = [float(np.average(loglam <= qs(logM, z), weights=weights))
                 for qs in self.q_surfaces]
        self.fit_info["empirical_coverage"] = cover

    # -- prediction ---------------------------------------------------------

    def _prep_query(self, logM, z):
        logM = np.asarray(logM, dtype=float)
        z = np.asarray(z, dtype=float)
        if self.clip_query:
            logM = np.clip(logM, *self.logM_range)
            z = np.clip(z, *self.z_range)
        return np.broadcast_arrays(logM, z)

    def active_fraction(self, logM, z):
        """P(lambda > lam_floor | logM, z).  Returns 1.0 if not censoring."""
        logM_q, z_q = self._prep_query(logM, z)
        if self.f_active is None:
            return np.ones_like(logM_q)
        return self.f_active(logM_q, z_q)

    def quantiles(self, logM, z, levels=None):
        """Predicted loglam quantiles of the *above-floor* population.

        Monotonised in p.  Returns shape ``(n_levels,) + broadcast(logM, z).shape``.

        Note these are quantiles of the shape model only; with
        ``floor_mode="censored"`` the unconditional distribution also has a point
        mass ``1 - active_fraction`` at the floor.
        """
        from scipy.special import ndtri

        logM_q, z_q = self._prep_query(logM, z)
        levels = self.quantile_levels if levels is None else np.asarray(levels, dtype=float)
        bshape = logM_q.shape

        if self.model == "lognormal":
            mu = self.mu_surface(logM_q, z_q)
            sig = 10.0 ** self.logsig_surface(logM_q, z_q)
            tq = ndtri(np.clip(levels, 1e-12, 1 - 1e-12))
            return mu[None, ...] + tq.reshape((-1,) + (1,) * len(bshape)) * sig[None, ...]

        vals = np.stack([qs(logM_q, z_q) for qs in self.q_surfaces], axis=0)
        vals = np.sort(vals, axis=0)  # enforce monotonicity in p
        if levels is self.quantile_levels or np.array_equal(levels, self.quantile_levels):
            return vals
        # re-interpolate onto requested levels, in probit space (see _draw_quantile)
        t_knots = ndtri(self.quantile_levels)
        t_q = ndtri(np.clip(levels, 1e-12, 1 - 1e-12))
        idx = np.clip(np.searchsorted(t_knots, t_q) - 1, 0, len(t_knots) - 2)
        sl = (slice(None),) + (None,) * len(bshape)
        q0, q1 = vals[idx], vals[idx + 1]
        t0, t1 = t_knots[idx][sl], t_knots[idx + 1][sl]
        return q0 + (q1 - q0) * (t_q[sl] - t0) / (t1 - t0)

    # -- sampling -----------------------------------------------------------

    def draw(self, logM_total, z, size=None, rng=None, return_log=False):
        """Draw lambda_Edd (linear) for the given (log10 M_total, z).

        Parameters
        ----------
        logM_total : scalar or array
            log10 of the *binary total* mass in Msun.
        z : scalar or array
            Redshift.  Broadcast against `logM_total`.
        size : int or tuple, optional
            Number of draws.  ``None`` -> one draw per broadcast query point,
            output shape = broadcast shape.  Otherwise output shape is
            ``tuple(size) + broadcast_shape`` (numpy convention).
        rng : np.random.Generator, optional
        return_log : bool
            Return log10(lambda) instead of lambda.

        Returns
        -------
        lam : ndarray
            Eddington ratios.  Inactive draws are returned at exactly
            ``lam_floor`` when ``floor_mode="censored"``.
        """
        rng = np.random.default_rng() if rng is None else rng
        logM_q, z_q = self._prep_query(logM_total, z)
        bshape = logM_q.shape

        if size is None:
            out_shape = bshape
        else:
            size_t = (int(size),) if np.isscalar(size) else tuple(size)
            out_shape = size_t + bshape

        u = rng.uniform(0.0, 1.0, size=out_shape)

        if self.model == "lognormal":
            loglam = self._draw_lognormal(logM_q, z_q, u)
        else:
            loglam = self._draw_quantile(logM_q, z_q, u)

        if self.floor_mode == "censored":
            p_act = np.broadcast_to(self.f_active(logM_q, z_q), bshape)
            inactive = rng.uniform(0.0, 1.0, size=out_shape) > p_act
            loglam = np.where(inactive, self.loglam_floor, loglam)
        if self.floor_mode in ("censored", "clip"):
            loglam = np.maximum(loglam, self.loglam_floor)

        return loglam if return_log else 10.0 ** loglam

    def _draw_lognormal(self, logM_q, z_q, u):
        from scipy.special import ndtr, ndtri

        mu = np.broadcast_to(self.mu_surface(logM_q, z_q), logM_q.shape)
        sig = np.broadcast_to(10.0 ** self.logsig_surface(logM_q, z_q), logM_q.shape)
        if self.floor_mode == "censored":
            # exact truncated-normal inverse CDF: the shape model describes the
            # above-floor population, so sample it truncated rather than clipping
            a = (self.loglam_floor - mu) / sig
            lo = ndtr(a)
            uu = lo + u * (1.0 - lo)
            return mu + sig * ndtri(np.clip(uu, 1e-12, 1 - 1e-12))
        return mu + sig * ndtri(np.clip(u, 1e-12, 1 - 1e-12))

    def _draw_quantile(self, logM_q, z_q, u):
        from scipy.special import ndtri

        # (n_levels,) + bshape
        qvals = np.stack([qs(logM_q, z_q) for qs in self.q_surfaces], axis=0)
        qvals = np.broadcast_to(qvals, (len(self.quantile_levels),) + logM_q.shape)
        qvals = np.sort(qvals, axis=0)

        t_knots = ndtri(self.quantile_levels)
        t_q = ndtri(np.clip(u, 1e-12, 1 - 1e-12))

        # broadcast the per-query quantile ladder up to the output shape
        extra = u.ndim - logM_q.ndim
        q_b = qvals.reshape(qvals.shape[:1] + (1,) * extra + logM_q.shape)
        q_b = np.broadcast_to(q_b, (len(t_knots),) + u.shape)

        idx = np.clip(np.searchsorted(t_knots, t_q) - 1, 0, len(t_knots) - 2)
        take = lambda k: np.take_along_axis(q_b, k[None, ...], axis=0)[0]
        q0, q1 = take(idx), take(idx + 1)
        t0, t1 = t_knots[idx], t_knots[idx + 1]
        return q0 + (q1 - q0) * (t_q - t0) / (t1 - t0)

    # -- diagnostics --------------------------------------------------------

    def support_report(self, logM_total, z=None, verbose=True):
        """Quantify how far a query population sits outside the fitted support."""
        logM_total = np.atleast_1d(np.asarray(logM_total, float)).ravel()
        rep = {
            "logM_fit_range": self.logM_range,
            "logM_query_max": float(np.nanmax(logM_total)),
            "logM_query_min": float(np.nanmin(logM_total)),
            "frac_above_logM_support": float(np.mean(logM_total > self.logM_range[1])),
            "frac_below_logM_support": float(np.mean(logM_total < self.logM_range[0])),
            "dex_beyond_max": float(max(0.0, np.nanmax(logM_total) - self.logM_range[1])),
            "clip_query": self.clip_query,
        }
        if z is not None:
            z = np.atleast_1d(np.asarray(z, float)).ravel()
            rep["z_fit_range"] = self.z_range
            rep["frac_outside_z_support"] = float(
                np.mean((z < self.z_range[0]) | (z > self.z_range[1])))
        if verbose:
            print("Extrapolation report")
            print(f"  fitted single-BH logM range : "
                  f"[{self.logM_range[0]:.2f}, {self.logM_range[1]:.2f}]")
            print(f"  queried logM_total range    : "
                  f"[{rep['logM_query_min']:.2f}, {rep['logM_query_max']:.2f}]")
            print(f"  fraction above support      : "
                  f"{rep['frac_above_logM_support']:.3%}  "
                  f"(max {rep['dex_beyond_max']:.2f} dex beyond)")
            if z is not None:
                print(f"  fraction outside z support  : {rep['frac_outside_z_support']:.3%}")
            print(f"  clip_query                  : {self.clip_query}")
        return rep

    def summary(self):
        lines = [
            f"EddingtonSampler(model={self.model!r}, degree={self.degree}, "
            f"floor_mode={self.floor_mode!r}, lam_floor={self.lam_floor:.1e})",
            f"  particles      : {self.n_finite} finite / {self.n_input} input",
            f"  fit to         : {self.fit_info.get('n_fit', '-')} particles",
            f"  logM range     : [{self.logM_range[0]:.2f}, {self.logM_range[1]:.2f}]",
            f"  z range        : [{self.z_range[0]:.2f}, {self.z_range[1]:.2f}]",
        ]
        if "active_fraction_global" in self.fit_info:
            lines.append(f"  active frac    : {self.fit_info['active_fraction_global']:.3%} "
                         f"above lambda={self.lam_floor:.1e}")
        if self.model == "quantile" and "empirical_coverage" in self.fit_info:
            cov = ", ".join(f"{p:.2f}->{c:.3f}" for p, c in
                            zip(self.quantile_levels, self.fit_info["empirical_coverage"]))
            lines.append(f"  coverage       : {cov}")
        if self.model == "lognormal":
            lines.append(f"  resid std      : {self.fit_info.get('resid_std', float('nan')):.3f} dex")
        return "\n".join(lines)

    # -- persistence --------------------------------------------------------

    def save(self, path):
        """Persist fitted coefficients only -- never the raw particle cloud."""
        state = {
            "format_version": 1,
            "model": self.model,
            "lam_floor": self.lam_floor,
            "floor_mode": self.floor_mode,
            "degree": self.degree,
            "ridge": self.ridge,
            "clip_query": self.clip_query,
            "quantile_levels": self.quantile_levels.tolist(),
            "logM_range": list(self.logM_range),
            "z_range": list(self.z_range),
            "n_input": self.n_input,
            "n_finite": self.n_finite,
            "fit_info": self.fit_info,
            "f_active": self.f_active.to_dict() if self.f_active is not None else None,
            "mu_surface": self.mu_surface.to_dict() if self.mu_surface is not None else None,
            "logsig_surface": (self.logsig_surface.to_dict()
                               if self.logsig_surface is not None else None),
            "q_surfaces": ([qs.to_dict() for qs in self.q_surfaces]
                           if self.q_surfaces is not None else None),
        }
        path = str(path)
        if not path.endswith(".json"):
            path = path + ".json"
        with open(path, "w") as fobj:
            json.dump(state, fobj, indent=2)
        return path

    @classmethod
    def load(cls, path):
        path = str(path)
        if not path.endswith(".json"):
            path = path + ".json"
        with open(path) as fobj:
            state = json.load(fobj)

        obj = cls.__new__(cls)
        obj.model = state["model"]
        obj.lam_floor = state["lam_floor"]
        obj.loglam_floor = np.log10(obj.lam_floor)
        obj.floor_mode = state["floor_mode"]
        obj.degree = state["degree"]
        obj.ridge = state["ridge"]
        obj.clip_query = state["clip_query"]
        obj.quantile_levels = np.asarray(state["quantile_levels"], dtype=float)
        obj.logM_range = tuple(state["logM_range"])
        obj.z_range = tuple(state["z_range"])
        obj.n_input = state["n_input"]
        obj.n_finite = state["n_finite"]
        obj.fit_info = state["fit_info"]
        obj.loglam = obj.logM = obj.z = obj.weights = None  # raw data not persisted

        obj.f_active = (LogisticSurface.from_dict(state["f_active"])
                        if state["f_active"] else None)
        obj.mu_surface = (PolySurface.from_dict(state["mu_surface"])
                          if state["mu_surface"] else None)
        obj.logsig_surface = (PolySurface.from_dict(state["logsig_surface"])
                              if state["logsig_surface"] else None)
        obj.q_surfaces = ([QuantileSurface.from_dict(d) for d in state["q_surfaces"]]
                          if state["q_surfaces"] else None)
        return obj


# ----------------------------------------------------------------------------
# synthetic data, for unit-testing the machinery with a known ground truth
# ----------------------------------------------------------------------------

def make_mock_population(n=200_000, seed=12345, bimodal=True):
    """Mock BH particle cloud with a *known* conditional lambda distribution.

    Lets the sampler be validated end-to-end without touching the sim, and gives
    a case where the right answer is known analytically.

    Returns
    -------
    loglam, logM, z : (n,) arrays
    truth : dict with callables mu(logM,z), sigma(logM,z), f_active(logM,z)
    """
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.0, 7.0, n)
    # mass function: more low-mass BHs, and high-mass BHs only at low z
    logM = 5.5 + rng.exponential(0.8, n) - 0.12 * z
    logM = np.clip(logM, 5.0, 10.0)

    def mu_true(lm, zz):
        return -2.2 - 0.55 * (lm - 7.0) + 0.30 * zz - 0.02 * zz ** 2

    def sig_true(lm, zz):
        return 0.55 + 0.09 * (lm - 7.0) + 0.03 * zz

    def fact_true(lm, zz):
        eta = 0.4 - 0.9 * (lm - 7.0) + 0.55 * zz
        return 1.0 / (1.0 + np.exp(-eta))

    loglam = mu_true(logM, z) + sig_true(logM, z) * rng.standard_normal(n)
    if bimodal:
        quiescent = rng.uniform(size=n) > fact_true(logM, z)
        loglam = np.where(quiescent, -6.0 - rng.exponential(1.5, n), loglam)
    truth = dict(mu=mu_true, sigma=sig_true, f_active=fact_true)
    return loglam, logM, z, truth
