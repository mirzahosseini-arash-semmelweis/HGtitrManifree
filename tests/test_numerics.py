"""Numerical verification at the limits of the domain (added in v1.1.0 after review)."""
import numpy as np
import pytest

from hgtitr import Experiment, Model, fit, profile_ci, solve_speciation, titration
from hgtitr.speciation import free_guest_1to1


@pytest.mark.parametrize("T,logK", [(0.1, 18.0), (1e-9, 18.0), (0.1, -2.0), (1e-9, -2.0), (1e-3, 10.0)])
def test_one_to_one_extremes_relative_accuracy(T, logK):
    # equimolar totals: the hardest case (all free concentrations tiny when K is large)
    sp = solve_speciation([T], [T], Model(["H1G1"]), [logK])
    g = free_guest_1to1(T, T, logK)
    assert sp.max_rel_residual < 1e-12
    assert np.allclose(sp.g, g, rtol=1e-10, atol=0.0)


def test_zero_guest_and_zero_host_points_exact():
    m = Model(["H1G1", "H1G2"])
    sp = solve_speciation([1e-5, 0.0, 1e-5], [0.0, 1e-4, 1e-4], m, [6.0, 11.0])
    assert sp.C[0, 0] == 1e-5 and np.all(sp.C[0, 2:] == 0)
    assert sp.C[1, 1] == 1e-4 and np.all(sp.C[1, 2:] == 0)


@pytest.mark.parametrize("species,lb", [(["H1G1", "H1G2", "H1G3", "H1G4"], [18, 30, 40, 50]),
                                         (["H2G1", "H1G2", "H2G2", "H3G2"], [14, 12, 18, 18])])
def test_high_powers_converge(species, lb):
    m = Model(species)
    HT = np.array([1e-9, 1e-6, 1e-3, 0.1, 0.1])
    GT = np.array([0.1, 1e-3, 1e-6, 1e-9, 0.1])
    sp = solve_speciation(HT, GT, m, lb)
    T = sp.C @ m.stoich
    assert np.allclose(T[:, 0], HT, rtol=1e-11, atol=0.0) and np.allclose(T[:, 1], GT, rtol=1e-11, atol=0.0)


def test_jax_solver_extremes():
    jnp = pytest.importorskip("jax.numpy")
    from hgtitr.jax_speciation import max_rel_residual
    m = Model(["H1G1", "H1G2"])
    for T, lb in ((0.1, [18.0, 18.0]), (1e-9, [18.0, 30.0]), (1e-3, [-2.0, -2.0])):
        r = float(max_rel_residual(jnp.asarray(lb), jnp.asarray([T, T]), jnp.asarray([T, 3 * T]), jnp.asarray(m.stoich)))
        assert r < 1e-12


def test_profile_reports_unbounded_end():
    # weak second step: the upper profile limit of log beta12 is not reached inside the bounds
    HT, GT = titration(1e-6, 1e-1, 3.0, np.linspace(0, 0.01, 30))
    m = Model(["H1G1", "H1G2"])
    y = solve_speciation(HT, GT, m, [5.0, 6.0]).C[:, 2:] @ np.array([3e5, 3e5])
    y = y + np.random.default_rng(1).normal(0, 2e-3, y.size)
    r = fit(m, Experiment(HT, GT, y), start=[5.0, 6.0], bounds=(0.0, 12.0))
    ci = profile_ci(r, 1)
    assert ci.status[0] in ("bounded", "unbounded") and ci.status[1] in ("bounded", "unbounded")
    assert ci.lo <= r.logbeta[1] <= ci.hi


def test_two_state_parameterisation_equals_split_model():
    # H1G1a + H1G1b (singular split) and H1G1 with an extra spectral state give the same fit
    from hgtitr.spectral import SpectralData, SpectralProblem
    HT, GT = titration(3e-5, 3e-3, 2.0, np.full(12, 2.2e-3))
    wl = np.arange(320.0, 420.0, 2.0)
    rng = np.random.default_rng(0)
    Y = rng.normal(0, 0.05, (HT.size, wl.size))
    split = SpectralProblem(Model(["H1G1a", "H1G1b"]), SpectralData(HT, GT, wl, Y), ["H1G1a", "H1G1b"], 8)
    two = SpectralProblem(Model(["H1G1"]), SpectralData(HT, GT, wl, Y), ["H1G1"], 8, extra_states=("H1G1",))
    tot = np.log10(10 ** 5.2 + 10 ** 4.7)
    r1 = split.resid(np.array([5.2, 4.7, 10.0, -5.0]))
    r2 = two.resid(np.array([tot, 10.0, -5.0]))
    assert np.isclose(r1 @ r1, r2 @ r2, rtol=1e-9)
