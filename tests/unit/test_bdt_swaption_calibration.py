import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.rates_model_calibration import RatesModelCalibration
from financepy.models.bdt_tree import BDTTree
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, SwapTypes


@pytest.mark.parametrize(
    "steps,sigma,shift,first_forward,last_forward",
    [
        (20, 1.50, 0.00, 0.02000000, 0.00000001),
        (50, 1.00, 0.02, 0.03000000, -0.01999999),
        (50, 1.00, 0.02, -0.01999999, -0.01999999),
        (100, 0.20, 0.00, 0.03, 0.03),
    ],
)
def test_bdt_reprices_feasible_discount_curve(
    steps, sigma, shift, first_forward, last_forward
):
    dt = 0.25
    times = dt * np.arange(steps + 2)
    forwards = np.full(steps + 1, last_forward)
    forwards[: steps // 2] = first_forward
    discounts = np.exp(-dt * np.r_[0.0, np.cumsum(forwards)])

    model = BDTTree(sigma, num_time_steps=steps, shift=shift)
    model.build_tree(times[-2], times, discounts)

    # Arrow-Debreu prices must add up to the market price of the zero bond
    # at every fitted maturity, not merely at the end of the tree.
    np.testing.assert_allclose(model.qq.sum(axis=1), discounts, rtol=1e-13, atol=0.0)
    assert np.all(np.isfinite(model.rt))
    assert np.all(model.qq >= 0.0)


def test_bdt_european_swaption_state_price_parity():
    # Align expiry and coupon times to grid nodes so this tests the tree's
    # discount fit and payoff, not the existing date-to-grid approximation.
    times = np.arange(10) / 4.0
    discount = np.exp(-0.04 * times)
    model = BDTTree(0.64, num_time_steps=8)
    model.build_tree(2.0, times, discount)

    coupon = 0.016
    pay, receive = model.bermudan_swaption(
        1.0, 2.0, 1.0, 1.0, np.array([1.0, 1.5, 2.0]),
        np.array([0.0, coupon, coupon]), ExerciseTypes.EUROPEAN,
    )
    expected_difference = discount[4] - discount[8] - coupon * (discount[6] + discount[8])
    assert pay - receive == pytest.approx(expected_difference, abs=2e-14)


@pytest.mark.parametrize("sigma,shift", [(0.43, 0.0), (0.31, 0.02)])
def test_bdt_calibration_recovers_constant_volatility(sigma, shift):
    value_date = Date(1, 1, 2020)
    curve = FlatDiscountCurve(value_date, 0.03)
    # These need not be ATM or co-terminal: all model prices are obtained
    # through the same IborSwaption.value API used when repricing quotes.
    instruments = [
        IborSwaption(
            value_date, value_date.add_years(expiry), value_date.add_years(maturity),
            side, strike, FrequencyTypes.ANNUAL, DayCountTypes.ACT_365F,
        )
        for expiry, maturity, strike in [(1, 4, 0.03), (3, 7, 0.027), (5, 10, 0.033)]
        for side in (SwapTypes.PAY, SwapTypes.RECEIVE)
    ]
    kwargs = {"num_time_steps": 32, "shift": shift}
    quote_model = BDTTree(sigma, **kwargs)
    quotes = [s.value(value_date, curve, quote_model) for s in instruments]

    fit = RatesModelCalibration(
        value_date, curve, instruments, quotes, BDTTree,
        initial_params={"sigma": 0.11}, model_kwargs=kwargs,
    )
    assert isinstance(fit.model, BDTTree)
    assert fit.free_names == ["sigma"]
    assert fit.params["sigma"] == pytest.approx(sigma, rel=1e-8)
    assert fit.model.shift == shift
    assert fit.model.num_time_steps == kwargs["num_time_steps"]
    np.testing.assert_allclose(fit.model_prices, quotes, rtol=1e-8)


@pytest.mark.parametrize("sigma,shift", [(float("nan"), 0.00), (0.2, float("inf"))])
def test_bdt_rejects_nonfinite_parameters(sigma, shift):
    with pytest.raises(FinError, match="finite"):
        BDTTree(sigma, shift=shift)
