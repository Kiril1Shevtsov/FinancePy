# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.models.process_simulator import CIRNumericalSchemeTypes

from financepy.models.cir_montecarlo import (
    CIRMonteCarlo,
    satisfies_feller,
    meanr,
    variancer,
    zero_price,
    draw,
    rate_path_mc,
    zero_price_mc,
)

R0 = 0.03
A = 0.50
B = 0.04
SIGMA = 0.10
T = 2.0
DT = 1.0 / 252.0
SEED = 42


def test_cir_monte_carlo_stores_inputs():

    model = CIRMonteCarlo(A, B, SIGMA)

    assert model._a == A
    assert model._b == B
    assert model._sigma == SIGMA


def test_cir_repr():

    model = CIRMonteCarlo(A, B, SIGMA)

    s = repr(model)

    assert "CIRMonteCarlo" in s
    assert "SIGMA" in s
    assert "A" in s
    assert "B" in s


def test_satisfies_feller():

    assert satisfies_feller(0.50, 0.04, 0.10)
    assert not satisfies_feller(0.10, 0.01, 0.20)


def test_meanr_at_zero_time():

    assert np.isclose(meanr(R0, A, B, 0.0), R0, atol=1e-14)


def test_variancer_at_zero_time():

    assert np.isclose(variancer(R0, A, B, SIGMA, 0.0), 0.0, atol=1e-14)


def test_meanr_long_time_reverts_to_b():

    value = meanr(R0, A, B, 100.0)

    assert np.isclose(value, B, atol=1e-10)


def test_variancer_is_non_negative():

    value = variancer(R0, A, B, SIGMA, T)

    assert value >= 0.0


def test_zero_price_at_zero_time():

    assert zero_price(R0, A, B, SIGMA, 0.0) == 1.0


def test_zero_price_is_between_zero_and_one():

    value = zero_price(R0, A, B, SIGMA, T)

    assert 0.0 < value <= 1.0


def test_zero_price_is_stable_for_tiny_positive_volatility():

    value = zero_price(0.03, 0.1, 0.05, 1.0e-10, 10.0)

    assert value == pytest.approx(0.6882687528140472, rel=1.0e-12, abs=1.0e-14)


def test_zero_price_zero_volatility_matches_deterministic_integral():

    sigma = 0.0

    value = zero_price(R0, A, B, sigma, T)

    integral_mean = B * T + (R0 - B) * (1.0 - np.exp(-A * T)) / A
    expected = np.exp(-integral_mean)

    assert np.isclose(value, expected, atol=1e-14)


def test_draw_is_non_negative():

    for _ in range(100):
        r = draw(R0, A, B, SIGMA, DT)
        assert r >= 0.0


def test_exact_transition_is_absorbed_at_zero_when_b_is_zero():
    """The zero-degree chi-square mixture component is a point mass."""
    scheme = CIRNumericalSchemeTypes.EXACT.value

    assert draw(0.0, A, 0.0, SIGMA, 0.25) == 0.0
    path = rate_path_mc(0.0, A, 0.0, SIGMA, 1.0, 0.25, SEED, scheme)
    np.testing.assert_array_equal(path, np.zeros(5))
    assert zero_price_mc(0.0, A, 0.0, SIGMA, 1.0, 0.25, 10, SEED, scheme) == 1.0


@pytest.mark.parametrize(
    "scheme",
    [
        CIRNumericalSchemeTypes.EULER,
        CIRNumericalSchemeTypes.LOGNORMAL,
        CIRNumericalSchemeTypes.MILSTEIN,
        CIRNumericalSchemeTypes.KAHLJACKEL,
        CIRNumericalSchemeTypes.EXACT,
    ],
)
def test_rate_path_has_expected_length(scheme):

    t = 1.0
    dt = 0.30

    path = rate_path_mc(
        R0,
        A,
        B,
        SIGMA,
        t,
        dt,
        SEED,
        scheme.value,
    )

    expected_steps = int(np.ceil(t / dt))

    assert len(path) == expected_steps + 1
    assert path[0] == R0


@pytest.mark.parametrize(
    "scheme",
    [
        CIRNumericalSchemeTypes.LOGNORMAL,
        CIRNumericalSchemeTypes.EXACT,
    ],
)
def test_positive_schemes_produce_non_negative_paths(scheme):

    path = rate_path_mc(
        R0,
        A,
        B,
        SIGMA,
        T,
        DT,
        SEED,
        scheme.value,
    )

    assert np.all(path >= 0.0)


@pytest.mark.parametrize(
    "scheme",
    [
        CIRNumericalSchemeTypes.EULER,
        CIRNumericalSchemeTypes.LOGNORMAL,
        CIRNumericalSchemeTypes.MILSTEIN,
        CIRNumericalSchemeTypes.KAHLJACKEL,
        CIRNumericalSchemeTypes.EXACT,
    ],
)
def test_rate_path_is_reproducible_with_same_seed(scheme):

    path1 = rate_path_mc(
        R0,
        A,
        B,
        SIGMA,
        T,
        DT,
        SEED,
        scheme.value,
    )

    path2 = rate_path_mc(
        R0,
        A,
        B,
        SIGMA,
        T,
        DT,
        SEED,
        scheme.value,
    )

    assert np.allclose(path1, path2)


@pytest.mark.parametrize(
    "scheme",
    [
        CIRNumericalSchemeTypes.EULER,
        CIRNumericalSchemeTypes.LOGNORMAL,
        CIRNumericalSchemeTypes.MILSTEIN,
        CIRNumericalSchemeTypes.KAHLJACKEL,
        CIRNumericalSchemeTypes.EXACT,
    ],
)
def test_zero_price_mc_at_zero_time(scheme):

    value = zero_price_mc(
        R0,
        A,
        B,
        SIGMA,
        0.0,
        DT,
        100,
        SEED,
        scheme.value,
    )

    assert value == 1.0


@pytest.mark.parametrize(
    "scheme",
    [
        CIRNumericalSchemeTypes.LOGNORMAL,
        CIRNumericalSchemeTypes.EXACT,
    ],
)
def test_zero_price_mc_reasonable_against_analytic(scheme):

    analytic = zero_price(R0, A, B, SIGMA, 1.0)

    mc = zero_price_mc(
        R0,
        A,
        B,
        SIGMA,
        1.0,
        1.0 / 52.0,
        20000,
        SEED,
        scheme.value,
    )

    assert np.isclose(mc, analytic, atol=5.0e-3)


@pytest.mark.parametrize(
    "scheme",
    [
        CIRNumericalSchemeTypes.EULER,
        CIRNumericalSchemeTypes.LOGNORMAL,
        CIRNumericalSchemeTypes.MILSTEIN,
        CIRNumericalSchemeTypes.KAHLJACKEL,
        CIRNumericalSchemeTypes.EXACT,
    ],
)
def test_zero_price_mc_zero_vol_is_trapezoid_of_deterministic_path(scheme):

    # With sigma = 0 every path is the same deterministic recursion, so the
    # estimate must equal exp(-trapezoid) of that path to rounding. An extra
    # r0 in the accumulator would show up as a factor exp(-r0 dt / 2).
    r0 = 0.08
    a = 0.30
    b = 0.03
    t = 4.0
    dt = 0.25

    num_steps = int(np.ceil(t / dt))
    dt_eff = t / num_steps

    # Euler and Milstein step the drift explicitly; the other schemes step the exact mean.
    explicit_drift = scheme in (CIRNumericalSchemeTypes.EULER, CIRNumericalSchemeTypes.MILSTEIN)

    path = np.empty(num_steps + 1)
    path[0] = r0

    for i in range(1, num_steps + 1):
        if explicit_drift:
            path[i] = path[i - 1] + a * (b - path[i - 1]) * dt_eff
        else:
            path[i] = b + (path[i - 1] - b) * np.exp(-a * dt_eff)

    integral = dt_eff * (0.5 * path[0] + path[1:-1].sum() + 0.5 * path[-1])
    expected = np.exp(-integral)

    mc = zero_price_mc(r0, a, b, 0.0, t, dt, 3, SEED, scheme.value)

    assert mc == pytest.approx(expected, rel=1.0e-12)


def test_zero_price_mc_exact_scheme_matches_closed_form_from_long_run_mean():

    # Starting at r0 = b the mean rate is flat, so the trapezoid error of the
    # rate integral has zero mean and the EXACT sampler reproduces the closed
    # form up to Monte Carlo noise even with a coarse step. The standard error
    # of this estimate is about 1.3e-4; the tolerance is under four of them.
    r0 = 0.05
    a = 0.50
    b = 0.05
    sigma = 0.05
    t = 5.0
    dt = 0.50

    analytic = zero_price(r0, a, b, sigma, t)

    mc = zero_price_mc(
        r0,
        a,
        b,
        sigma,
        t,
        dt,
        50000,
        SEED,
        CIRNumericalSchemeTypes.EXACT.value,
    )

    assert mc == pytest.approx(analytic, abs=5.0e-4)


def test_exact_scheme_terminal_mean_matches_analytic_mean():

    num_paths = 20000
    terminal_rates = np.empty(num_paths)

    for i in range(num_paths):
        path = rate_path_mc(
            R0,
            A,
            B,
            SIGMA,
            1.0,
            1.0 / 12.0,
            SEED + i,
            CIRNumericalSchemeTypes.EXACT.value,
        )
        terminal_rates[i] = path[-1]

    expected = meanr(R0, A, B, 1.0)

    assert np.isclose(np.mean(terminal_rates), expected, atol=2.0e-3)


def test_exact_scheme_terminal_variance_matches_analytic_variance():

    num_paths = 20000
    terminal_rates = np.empty(num_paths)

    for i in range(num_paths):
        path = rate_path_mc(
            R0,
            A,
            B,
            SIGMA,
            1.0,
            1.0 / 12.0,
            SEED + i,
            CIRNumericalSchemeTypes.EXACT.value,
        )
        terminal_rates[i] = path[-1]

    expected = variancer(R0, A, B, SIGMA, 1.0)

    assert np.isclose(np.var(terminal_rates), expected, atol=2.0e-4)


@pytest.mark.parametrize(
    "bad_args",
    [
        (-0.01, A, B, SIGMA, T, DT),
        (R0, 0.0, B, SIGMA, T, DT),
        (R0, A, -0.01, SIGMA, T, DT),
        (R0, A, B, -0.01, T, DT),
        (R0, A, B, SIGMA, -1.0, DT),
        (R0, A, B, SIGMA, T, 0.0),
    ],
)
def test_rate_path_rejects_bad_inputs(bad_args):

    r0, a, b, sigma, t, dt = bad_args

    with pytest.raises(ValueError):
        rate_path_mc(
            r0,
            a,
            b,
            sigma,
            t,
            dt,
            SEED,
            CIRNumericalSchemeTypes.EXACT.value,
        )


def test_zero_price_mc_rejects_non_positive_num_paths():

    with pytest.raises(ValueError):
        zero_price_mc(
            R0,
            A,
            B,
            SIGMA,
            T,
            DT,
            0,
            SEED,
            CIRNumericalSchemeTypes.EXACT.value,
        )
