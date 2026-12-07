"""One-factor Hull-White simulation for co-terminal swaptions."""

import numpy as np


def _decay_integral(a, t):
    """Integral of exp(-a*s) over [0,t], including the Ho-Lee limit."""
    return t if a == 0.0 else -np.expm1(-a * t) / a


def _exercise_steps(times, dfs, coupons, num_exercises, a, sigma, side, n, rng):
    """Simulate exact Gaussian transitions and payoffs in terminal-bond units."""
    state = np.zeros(n)
    var = 0.0
    previous = 0.0
    log_forward_df = np.log(dfs) - np.log(dfs[-1])

    for i, t in enumerate(times[:num_exercises]):
        dt = t - previous
        decay = np.exp(-a * dt)
        step_sd = sigma * np.sqrt(_decay_integral(2.0 * a, dt))
        state *= decay
        if step_sd > 0:
            state += step_sd * rng.standard_normal(n)
        var = decay**2 * var + step_sd**2
        previous = t

        # Under the terminal forward measure, state is the centered OU
        # factor. The log bond ratio for payment date u has loading
        # B(t,M)-B(t,u), and its mean ratio must be P(0,u)/P(0,M).
        u = times[i:]
        b = np.exp(-a * (u - t)) * _decay_integral(a, times[-1] - u)
        log_base = log_forward_df[i:] - 0.5 * b**2 * var

        # Floating leg at par in the single-curve model: 1 - P(t,M).
        # Exclude coupons paid at or before exercise. coupons[j] is the
        # fixed payment per unit notional at times[j+1].
        swap = np.expm1(log_base[0] + b[0] * state)
        for j, coupon in enumerate(coupons[i:], start=1):
            if coupon != 0.0:
                swap -= coupon * np.exp(log_base[j] + b[j] * state)
        yield state, np.maximum(side * swap, 0.0)


def _train_policy(states, payoffs):
    """Regress realized continuation cashflows, only on in-the-money paths."""
    policy = [None] * (len(states) - 1)
    cashflows = payoffs[-1].copy()
    for i in range(len(policy) - 1, -1, -1):
        itm = payoffs[i] > 0.0
        if not np.any(itm):
            # No exercise region observed; fall through to the later policy.
            continue

        x = states[i, itm]
        y = cashflows[itm]
        # Standardize before solving, including the deterministic exercise-at-
        # valuation case. A constant fit is sufficient for a single state.
        center, scale = x.mean(), x.std()
        if scale == 0.0 or len(x) == 1:
            scale, beta = 1.0, np.array([y.mean()])
        else:
            degree = min(2, len(x) - 1)
            basis = np.polynomial.polynomial.polyvander((x - center) / scale, degree)
            beta = np.linalg.lstsq(basis, y, rcond=None)[0]
        policy[i] = (center, scale, beta)
        exercise = _exercise(states[i], payoffs[i], policy[i])
        cashflows[exercise] = payoffs[i, exercise]
    return policy


def _exercise(states, payoffs, rule):
    center, scale, beta = rule
    continuation = np.polynomial.polynomial.polyval((states - center) / scale, beta)
    return payoffs > np.maximum(continuation, 0.0)


def price_hw_swaption_lsmc(
    times,
    dfs,
    coupons,
    num_exercises,
    a,
    sigma,
    side,
    num_training_paths,
    num_paths,
    seed,
):
    """Price and standard error from independent training and valuation paths.

    times is [first exercise time, fixed payment times]; dfs are discount
    factors from the valuation date. Terminal time is the last payment date.
    """
    if sigma == 0.0:
        steps = _exercise_steps(times, dfs, coupons, num_exercises, a, 0.0, side, 1, None)
        return float(dfs[-1] * max(payoff[0] for _, payoff in steps)), 0.0

    training_seed, valuation_seed = np.random.SeedSequence(seed).spawn(2)
    policy = []
    if num_exercises > 1:
        states = np.empty((num_exercises, num_training_paths))
        payoffs = np.empty_like(states)
        steps = _exercise_steps(
            times, dfs, coupons, num_exercises, a, sigma, side, num_training_paths,
            np.random.default_rng(training_seed),
        )
        for i, (state, payoff) in enumerate(steps):
            states[i], payoffs[i] = state, payoff
        policy = _train_policy(states, payoffs)
        del states, payoffs

    # The trained policy can be evaluated forward without storing path
    # history. Each path contributes once, at its first exercise.
    valuation_steps = _exercise_steps(
        times, dfs, coupons, num_exercises, a, sigma, side, num_paths,
        np.random.default_rng(valuation_seed),
    )
    alive = np.ones(num_paths, dtype=bool)
    cashflows = np.zeros(num_paths)
    for i, (state, payoff) in enumerate(valuation_steps):
        if i == num_exercises - 1:
            cashflows[alive] = payoff[alive]
        elif policy[i] is not None:
            exercise = alive & _exercise(state, payoff, policy[i])
            cashflows[exercise] = payoff[exercise]
            alive[exercise] = False
            if not np.any(alive):
                break
    pv = dfs[-1] * cashflows
    return float(pv.mean()), float(pv.std(ddof=1) / np.sqrt(num_paths))
