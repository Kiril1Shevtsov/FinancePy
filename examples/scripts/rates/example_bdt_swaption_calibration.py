"""Fit constant BDT short-rate volatility to European swaption prices."""

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.rates_model_calibration import RatesModelCalibration
from financepy.models.bdt_tree import BDTTree
from financepy.models.black import Black
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes


def main():
    value_date = Date(1, 1, 2020)
    curve = FlatDiscountCurve(value_date, 0.03)
    swaptions = [
        IborSwaption(
            value_date, value_date.add_years(expiry), value_date.add_years(10),
            SwapTypes.PAY, 0.03, FrequencyTypes.ANNUAL, DayCountTypes.ACT_365F,
        )
        for expiry in (1, 2, 3, 5, 7)
    ]
    # Illustrative Black quotes from the existing Hull-White example, not
    # a synthetic exact BDT fit. BDT's fitted sigma is log-rate volatility.
    prices = [
        swaption.value(value_date, curve, Black(vol))
        for swaption, vol in zip(swaptions, (0.275, 0.272, 0.270, 0.271, 0.276))
    ]
    fit = RatesModelCalibration(
        value_date, curve, swaptions, prices, BDTTree,
        model_kwargs={"num_time_steps": 100, "shift": 0.0},
    )
    print(fit)
    fit.check_calibration(verbose=True)


if __name__ == "__main__":
    main()
