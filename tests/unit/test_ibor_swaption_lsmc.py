import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.products.rates.ibor_bermudan_swaption import IborBermudanSwaption
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, SwapTypes


VALUE_DT = Date(3, 1, 2022)
CURVE = FlatDiscountCurve(VALUE_DT, 0.045)
NOTIONAL = 1_000_000
STRIKE = 0.046


def _option(side, exercise_type, first_year=1, maturity_year=6, notional=NOTIONAL):
    return IborBermudanSwaption(
        VALUE_DT,
        VALUE_DT.add_years(first_year),
        VALUE_DT.add_years(maturity_year),
        side,
        exercise_type,
        STRIKE,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_365F,
        notional=notional,
        calendar_type=CalendarTypes.NONE,
    )


def _single_exercise_reference(first_year, maturity_year, side, a, sigma):
    """Integrate under the first-exercise forward measure, not the MC measure."""
    dates = [VALUE_DT.add_years(i) for i in range(first_year, maturity_year + 1)]
    times = np.array([(d - VALUE_DT) / 365 for d in dates])
    t = times[0]
    df = CURVE.df(dates)
    coupons = STRIKE * np.diff(times)

    # A bond discounted by the expiry bond is lognormal under that bond's
    # measure. Its standard deviation in log space is the Hull-White
    # bond-option volatility; all maturities use the same normal variable.
    if a == 0:
        std = sigma * np.sqrt(t) * (times[1:] - t)
    else:
        std = (
            sigma * np.sqrt((1 - np.exp(-2 * a * t)) / (2 * a))
            * (1 - np.exp(-a * (times[1:] - t))) / a
        )

    def integrand(z):
        future_bonds = (df[1:] / df[0]) * np.exp(std * z - 0.5 * std**2)
        remaining_swap = 1.0 - future_bonds[-1] - coupons @ future_bonds
        return max(side * remaining_swap, 0.0) * norm.pdf(z)

    return NOTIONAL * df[0] * quad(integrand, -12, 12, epsabs=1e-11)[0]


@pytest.mark.parametrize(("swap_side", "sign"), [(SwapTypes.PAY, 1), (SwapTypes.RECEIVE, -1)])
@pytest.mark.parametrize("mean_reversion", [0.0, 0.05])
def test_lsmc_european_agrees_with_independent_expiry_measure(swap_side, sign, mean_reversion):
    option = _option(swap_side, ExerciseTypes.EUROPEAN)
    model = HWTree(0.01, mean_reversion)
    price, standard_error = option.value_lsmc(VALUE_DT, CURVE, model, num_paths=65_536, seed=287)
    reference = _single_exercise_reference(1, 6, sign, mean_reversion, 0.01)
    assert standard_error > 0
    assert abs(price - reference) < 4 * standard_error
    assert not model.tree_built


@pytest.mark.parametrize(("swap_side", "sign"), [(SwapTypes.PAY, 1), (SwapTypes.RECEIVE, -1)])
def test_lsmc_bermudan_bounds_and_tree_agreement(swap_side, sign):
    option = _option(swap_side, ExerciseTypes.BERMUDAN)
    model = HWTree(0.01, 0.05, 800)
    price, standard_error = option.value_lsmc(
        VALUE_DT, CURVE, model, num_paths=95_000, num_training_paths=30_000, seed=412,
    )
    fixed_dates = [_single_exercise_reference(k, 6, sign, 0.05, 0.01) for k in range(1, 6)]
    assert max(fixed_dates) < price - 4 * standard_error
    assert price + 4 * standard_error < sum(fixed_dates)
    assert abs(price - option.value(VALUE_DT, CURVE, model)) < 4 * standard_error + 60


@pytest.mark.parametrize("side", [SwapTypes.PAY, SwapTypes.RECEIVE])
def test_lsmc_zero_volatility_is_exact(side):
    option = _option(side, ExerciseTypes.BERMUDAN, first_year=0)
    price, error = option.value_lsmc(VALUE_DT, CURVE, HWTree(0.0, 0.0), seed=793)
    dates = [VALUE_DT.add_years(i) for i in range(7)]
    dfs = CURVE.df(dates)
    coupons = STRIKE * np.diff([(d - VALUE_DT) / 365 for d in dates])
    exercise_values = [dfs[i] - dfs[-1] - coupons[i:] @ dfs[i + 1:] for i in range(6)]
    sign = 1 if side == SwapTypes.PAY else -1
    assert price == pytest.approx(NOTIONAL * max(0.0, max(sign * p for p in exercise_values)),
                                  abs=1e-8)
    assert error == 0.0


def test_lsmc_nonflat_curve_reanchors_date_factors():
    anchor = Date(17, 6, 2021)
    dates = [VALUE_DT.add_years(i) for i in range(6)]
    factors = np.array([0.98, 0.94, 0.89, 0.84, 0.78, 0.70])
    curve = DiscountCurve(
        anchor, dates, factors, curve_dc_type=DayCountTypes.THIRTY_E_360,
    )
    option = _option(SwapTypes.PAY, ExerciseTypes.BERMUDAN, maturity_year=5)
    price, error = option.value_lsmc(VALUE_DT, curve, HWTree(0.0, 0.05))

    # The quoted factors are from the curve anchor, not the valuation date.
    # They must be divided by the valuation-date factor. The coupon clock
    # (actual/365) is different from the input curve clock (30E/360).
    cpn = STRIKE * np.diff([(d - VALUE_DT) / 365 for d in dates])
    candidates = [factors[k] - factors[-1] - cpn[k:] @ factors[k+1:]
                  for k in range(1, len(dates)-1)]
    reference = NOTIONAL * max(0.0, max(candidates)) / factors[0]
    assert price == pytest.approx(reference, abs=1e-8)
    assert error == 0.0


def test_lsmc_one_exercise_reproducibility_and_notional():
    """A Bermudan with only one effective date is exactly European."""
    args = {"num_paths": 4096, "num_training_paths": 32, "seed": 17}
    model = HWTree(0.01, 0.05)
    euro = _option(SwapTypes.PAY, ExerciseTypes.EUROPEAN, maturity_year=2)
    berm = _option(SwapTypes.PAY, ExerciseTypes.BERMUDAN, maturity_year=2)
    euro_large = _option(SwapTypes.PAY, ExerciseTypes.EUROPEAN, maturity_year=2,
                         notional=2 * NOTIONAL)
    european = euro.value_lsmc(VALUE_DT, CURVE, model, **args)
    assert berm.value_lsmc(VALUE_DT, CURVE, model, **args) == european
    assert euro_large.value_lsmc(VALUE_DT, CURVE, model, **args) == tuple(2 * v for v in european)
    assert euro.value_lsmc(VALUE_DT, CURVE, model, **{**args, "num_training_paths": 33}) == european
    assert euro.value_lsmc(VALUE_DT, CURVE, model, **{**args, "seed": 18}) != european
    assert not model.tree_built


def test_lsmc_present_day_and_small_regression_samples():
    """Exercise today is deterministic, even with stochastic later dates."""
    option = _option(SwapTypes.RECEIVE, ExerciseTypes.BERMUDAN, first_year=0)
    model = HWTree(0.01, 0.05)
    # Ensures rank-deficient designs, one-point and no-ITM cases are valid.
    for seed in range(6):
        price, error = option.value_lsmc(
            VALUE_DT, CURVE, model, num_paths=64, num_training_paths=2, seed=seed,
        )
        assert price >= 0
        assert error >= 0
        assert np.isfinite(price + error)


def test_lsmc_rejects_invalid_inputs():
    option = _option(SwapTypes.PAY, ExerciseTypes.BERMUDAN)
    model = HWTree(0.01, 0.1)
    for args in ({"num_paths": 1}, {"num_paths": 3.5}, {"num_training_paths": 1}, {"seed": -1}):
        with pytest.raises(FinError):
            option.value_lsmc(VALUE_DT, CURVE, model, **args)
    with pytest.raises(FinError):
        option.value_lsmc(VALUE_DT, CURVE, BKTree(0.01, 0.1))
    with pytest.raises(FinError):
        option.value_lsmc(VALUE_DT.add_years(2), CURVE, model)
