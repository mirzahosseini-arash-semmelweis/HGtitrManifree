"""Differentiable speciation in JAX (for NUTS / HMC and autodiff Jacobians).

The primal solve is the same globally convergent Newton/Armijo iteration on
the convex potential used in :mod:`hgtitr.speciation`.  Derivatives are not
obtained by differentiating through the iterations; they follow from the
implicit function theorem at the solution x*(lnb, T):

    S^T c(x*, lnb) = T   =>   dx* = H^{-1} (dT - S^T (c * dlnb)),
    H = S^T diag(c) S.

This makes gradients exact, cheap and independent of the iteration count.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

LN10 = jnp.log(10.0)
_SOLVER = {"tol": 1e-13}


def set_solver_tol(tol: float) -> None:
    """Relative mass-balance tolerance of the JAX Newton solver (default 1e-13).

    Read when a model is traced, i.e. it applies to samplers built afterwards."""
    _SOLVER["tol"] = float(tol)
_ALPHAS = 0.5 ** jnp.arange(0, 40)


def _pot(x, lnb, S, T):
    c = jnp.exp(jnp.clip(lnb[None, :] + x @ S.T, -745.0, 700.0))
    return c.sum(1) - (T * x).sum(1), c


def _hess_solve(c, S, r):
    """H^{-1} r for H = S^T diag(c) S, expanded over species (Cauchy-Binet), no cancellation."""
    a, b = S[:, 0], S[:, 1]
    cross2 = (a[:, None] * b[None, :] - a[None, :] * b[:, None]) ** 2
    smax = jnp.max(c, axis=1, keepdims=True)
    v = c / smax
    det = 0.5 * jnp.einsum("nj,jk,nk->n", v, cross2, v)
    r0, r1 = r[:, :1], r[:, 1:]
    n0 = jnp.sum(v * b * (b * r0 - a * r1), axis=1)
    n1 = jnp.sum(v * a * (a * r1 - b * r0), axis=1)
    return jnp.stack([n0, n1], 1) / (det * smax[:, 0])[:, None]


def _newton_solve(lnb, T, S, tol=1e-13, maxiter=400):
    x0 = jnp.log(T)

    def cond(state):
        x, it = state
        _, c = _pot(x, lnb, S, T)
        rel = jnp.max(jnp.abs(c @ S - T) / T)
        return (rel > tol) & (it < maxiter)

    def body(state):
        x, it = state
        F, c = _pot(x, lnb, S, T)
        grad = c @ S - T
        dx = -_hess_solve(c, S, grad)
        slope = (grad * dx).sum(1)
        rel = jnp.max(jnp.abs(grad) / T, axis=1)
        trial = x[None] + _ALPHAS[:, None, None] * dx[None]
        Ft = jax.vmap(lambda xt: _pot(xt, lnb, S, T)[0])(trial)
        ok = Ft <= F[None] + 1e-4 * _ALPHAS[:, None] * slope[None] + 1e-15 * jnp.abs(F)[None]
        ok = ok.at[0].set(ok[0] | (rel < 1e-3))
        idx = jnp.argmax(ok, axis=0)  # first acceptable step length
        alpha = jnp.where(ok.any(0), _ALPHAS[idx], _ALPHAS[-1])
        return x + alpha[:, None] * dx, it + 1

    x, _ = jax.lax.while_loop(cond, body, (x0, 0))
    return x


@jax.custom_jvp
def solve_logfree(lnb_full, T, S):
    """ln free (h, g) at totals T (N, 2).  lnb_full includes 0, 0 for free H, G."""
    return _newton_solve(lnb_full, T, S, tol=_SOLVER["tol"])


@solve_logfree.defjvp
def _solve_jvp(primals, tangents):
    lnb, T, S = primals
    dlnb, dT, _ = tangents
    x = solve_logfree(lnb, T, S)
    _, c = _pot(x, lnb, S, T)
    rhs = dT - (c * dlnb[None, :]) @ S
    return x, _hess_solve(c, S, rhs)


def species_conc(logbeta, HT, GT, S):
    """Species concentrations (N, n_sp) [H, G, complexes] for log10 constants.

    Zero totals are floored at 1e-25 M, which is exact to double precision.
    """
    lnb = jnp.concatenate([jnp.zeros(2), LN10 * jnp.asarray(logbeta)])
    T = jnp.maximum(jnp.stack([HT, GT], 1), 1e-25)  # blank points: G_T = 0 -> 1e-25 M
    x = solve_logfree(lnb, T, S)
    return jnp.exp(jnp.clip(lnb[None, :] + x @ S.T, -745.0, 700.0))


def max_rel_residual(logbeta, HT, GT, S):
    """Largest relative mass-balance residual max|S^T c / T - 1| of the JAX solution (diagnostic)."""
    C = species_conc(logbeta, HT, GT, S)
    T = jnp.maximum(jnp.stack([HT, GT], 1), 1e-25)
    return jnp.max(jnp.abs(C @ S / T - 1.0))
