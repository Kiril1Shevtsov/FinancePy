############################################################################
# # Copyright (C) 2018, 2019, 2020 Dominic O'Kane
############################################################################

import numpy as np

from ...utils.date import Date
from ...utils.calendar import CalendarTypes
from ...utils.calendar import BusDayAdjustTypes
from ...utils.calendar import DateGenRuleTypes
from ...utils.day_count import DayCountTypes
from ...utils.frequency import FrequencyTypes
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.global_vars import ONE_MILLION
from ...utils.global_types import ExerciseTypes
from ...utils.global_types import SwapTypes
from ...utils.error import FinError
from ...utils.helpers import label_to_string, check_argument_types
from ...utils.check_values import check_curve_dt
from ...market.curves.discount_curve import DiscountCurve
from ...utils.valuation_log import log_value, log_table, log_row


from .ibor_swap import IborSwap

from ...models.bdt_tree import BDTTree
from ...models.bk_tree import BKTree
from ...models.hw_tree import HWTree
from ...models.hw_swaption_lsmc import price_hw_swaption_lsmc

#########################################################################


class IborBermudanSwaption:
    """This is the class for the Bermudan-style swaption, an option to
    enter into a swap (payer or receiver of the fixed coupon), that
    starts in the future and with a fixed maturity, at a swap rate
    fixed today. This swaption can be exercised on any of the fixed
    coupon payment dates after the first exercise date."""

    def __init__(
        self,
        settle_dt: Date,
        exercise_dt: Date,
        maturity_dt: Date,
        fixed_leg_type: SwapTypes,
        exercise_type: ExerciseTypes,
        fixed_cpn: float,
        fixed_freq_type: FrequencyTypes,
        fixed_dc_type: DayCountTypes,
        notional=ONE_MILLION,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.THIRTY_E_360,
        calendar_type=CalendarTypes.WEEKEND,
        bus_day_adjust_type=BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type=DateGenRuleTypes.BACKWARD,
    ) -> None:
        """Create a Bermudan swaption contract. This is an option to enter
        into a payer or receiver swap at a fixed coupon on all the fixed
        # leg coupon dates until the exercise date inclusive."""

        check_argument_types(self.__init__, locals())

        if settle_dt > exercise_dt:
            raise FinError("Settlement date must be before expiry date")

        if exercise_dt > maturity_dt:
            raise FinError("Exercise date must be before swap maturity date")

        if exercise_type == ExerciseTypes.AMERICAN:
            raise FinError("American optionality not supported.")

        self.settle_dt = settle_dt
        self.exercise_dt = exercise_dt
        self.maturity_dt = maturity_dt
        self.fixed_leg_type = fixed_leg_type
        self.exercise_type = exercise_type

        self.notional = notional

        self.fixed_cpn = fixed_cpn
        self.fixed_freq_type = fixed_freq_type
        self.fixed_dc_type = fixed_dc_type

        self.float_freq_type = float_freq_type
        self.float_dc_type = float_dc_type

        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.date_gen_rule_type = date_gen_rule_type

        self.pv01 = None
        self.fwd_swap_rate = None
        self.forward_df = None
        self.underlying_swap = None
        self.cpn_times = None
        self.cpn_flows = None
        self.call_times = None

    ###################################################################

    def value(self, value_dt: Date, discount_curve: DiscountCurve, model):
        """Value the Bermudan swaption using the specified model and a
        discount curve. The choices of model are the Hull-White model,
        the Black-Karasinski model and the Black-Derman-Toy model."""

        check_curve_dt(value_dt, discount_curve)

        self.underlying_swap = self._make_underlying_swap()

        #  I need to do this to generate the fixed leg flows
        self.pv01 = self.underlying_swap.pv01(value_dt, discount_curve)
        t_exp = (self.exercise_dt - value_dt) / G_DAYS_IN_YEAR
        t_mat = (self.maturity_dt - value_dt) / G_DAYS_IN_YEAR

        #################################################################
        # For the tree models we need to generate a vector of the coupons
        #################################################################

        cpn_times = [t_exp]
        cpn_flows = [0.0]

        # The first flow is the expiry date
        num_flows = len(self.underlying_swap.fixed_leg.payment_dts)

        swap = self.underlying_swap

        for i_flow in range(0, num_flows):

            flow_dt = self.underlying_swap.fixed_leg.payment_dts[i_flow]

            if flow_dt > self.exercise_dt:
                cpn_time = (flow_dt - value_dt) / G_DAYS_IN_YEAR
                cpn_flow = swap.fixed_leg.payments[i_flow] / self.notional
                cpn_times.append(cpn_time)
                cpn_flows.append(cpn_flow)

        cpn_times = np.array(cpn_times)
        cpn_flows = np.array(cpn_flows)

        self.cpn_times = cpn_times
        self.cpn_flows = cpn_flows

        # Allow exercise on coupon dates but control this later for europeans
        self.call_times = cpn_times

        df_times = discount_curve._times
        df_values = discount_curve._dfs

        face_amount = 1.0
        strike_price = 1.0  # Floating leg is assumed to price at par

        ##################################################################
        # For both models, the tree needs to extend out to maturity
        # because of the multi-callable nature of the Bermudan Swaption
        ##################################################################

        if isinstance(model, (BDTTree, BKTree, HWTree)):

            model.build_tree(t_mat, df_times, df_values)
            v = model.bermudan_swaption(
                t_exp,
                t_mat,
                strike_price,
                face_amount,
                cpn_times,
                cpn_flows,
                self.exercise_type,
            )
        else:

            raise FinError("Invalid model choice for Bermudan Swaption")

        if self.fixed_leg_type == SwapTypes.RECEIVE:
            v = self.notional * v[1]
        elif self.fixed_leg_type == SwapTypes.PAY:
            v = self.notional * v[0]

        return v

    def _make_underlying_swap(self):
        return IborSwap(
            self.exercise_dt,
            self.maturity_dt,
            self.fixed_leg_type,
            self.fixed_cpn,
            self.fixed_freq_type,
            self.fixed_dc_type,
            self.notional,
            0.0,
            self.float_freq_type,
            self.float_dc_type,
            self.calendar_type,
            self.bus_day_adjust_type,
            self.date_gen_rule_type,
        )

    ######################################################################

    def value_lsmc(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        model: HWTree,
        num_paths: int = 20_000,
        num_training_paths: int = 20_000,
        seed=None,
    ):
        """Price under one-factor Hull-White via Longstaff-Schwartz simulation.

        model supplies the volatility and mean reversion from an HWTree; the
        tree is not built or mutated. This is a single-curve model with no
        floating spread, as assumed by value(). Exercise is allowed on the
        first exercise date and subsequent fixed coupon dates before maturity
        (only the first date for a European). Returns (price, standard error)
        in currency units. The underlying dates and accrual factors come from
        the swap schedule; the model clock is actual days divided by 365.

        The stopping rule is fitted on num_training_paths and evaluated on
        num_paths independent paths. Its expected value is a lower bound
        on the optimal exercise value; a finite simulation need not be below
        that value. The standard error is conditional on the fitted rule; it
        does not measure the loss from using a suboptimal rule. Pass a
        nonnegative integer seed to reproduce the simulation.

        Reference: Longstaff and Schwartz (2001), doi:10.1093/rfs/14.1.113.
        """
        check_curve_dt(value_dt, discount_curve)
        if value_dt > self.exercise_dt:
            raise FinError("Valuation date is after first exercise")
        if not isinstance(model, HWTree):
            raise FinError("Longstaff-Schwartz valuation requires a Hull-White model")
        if not (np.isfinite(model.a) and np.isfinite(model.sigma)
                and model.a >= 0.0 and model.sigma >= 0.0):
            raise FinError("Invalid Hull-White parameters")
        for count in (num_paths, num_training_paths):
            if not isinstance(count, (int, np.integer)) or count < 2:
                raise FinError("Training and valuation require at least two paths each")
        if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
            raise FinError("Seed must be a nonnegative integer or None")
        if not np.isfinite(self.notional) or self.notional <= 0.0:
            raise FinError("Notional must be finite and positive")
        if self.exercise_type not in (ExerciseTypes.BERMUDAN, ExerciseTypes.EUROPEAN):
            raise FinError("Unsupported exercise type for Longstaff-Schwartz")
        if self.fixed_leg_type not in (SwapTypes.PAY, SwapTypes.RECEIVE):
            raise FinError("Fixed leg must be payer or receiver")

        if not np.isfinite(self.fixed_cpn):
            raise FinError("Fixed coupon must be finite")

        fixed_leg = self._make_underlying_swap().fixed_leg
        dates = [self.exercise_dt, *fixed_leg.payment_dts]
        times = np.array([(dt - value_dt) / G_DAYS_IN_YEAR for dt in dates])
        if np.any(np.diff(times) <= 0.0):
            raise FinError("Exercise and payment dates must be strictly increasing")
        df_today = discount_curve.df(value_dt)
        dfs = discount_curve.df(dates)
        if not np.isfinite(df_today) or df_today <= 0.0:
            raise FinError("Valuation-date discount factor must be finite and positive")
        dfs = dfs / df_today
        if np.any(~np.isfinite(dfs)) or np.any(dfs <= 0.0):
            raise FinError("Discount factors must be finite and positive")

        coupons = self.fixed_cpn * np.asarray(fixed_leg.year_fracs)
        num_exercises = len(times) - 1 if self.exercise_type == ExerciseTypes.BERMUDAN else 1
        side = 1.0 if self.fixed_leg_type == SwapTypes.PAY else -1.0
        price, error = price_hw_swaption_lsmc(
            times, dfs, coupons, num_exercises, model.a, model.sigma, side,
            num_training_paths, num_paths, seed,
        )
        return price * self.notional, error * self.notional

    ######################################################################

    def print_swaption_value(self):
        """Print the swaption value and the underlying swap details."""

        print("SWAP PV01:", self.pv01)

        n = len(self.cpn_times)
        for i in range(0, n):
            print("CPN TIME: ", self.cpn_times[i], "PAYMENT", self.cpn_flows[i])

        n = len(self.call_times)
        for i in range(0, n):
            print("CALL TIME: ", self.call_times[i])

    ######################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("EXERCISE DATE", self.exercise_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("SWAP FIXED LEG TYPE", self.fixed_leg_type)
        s += label_to_string("EXERCISE TYPE", self.exercise_type)
        s += label_to_string("FIXED COUPON", self.fixed_cpn)
        s += label_to_string("FIXED FREQUENCY", self.fixed_freq_type)
        s += label_to_string("FIXED DAYCOUNT", self.fixed_dc_type)
        s += label_to_string("FLOAT FREQUENCY", self.float_freq_type)
        s += label_to_string("FLOAT DAYCOUNT TYPE", self.float_dc_type)
        s += label_to_string("NOTIONAL", self.notional)
        return s

    #####################################################################

    def _print(self):
        print(self)


#########################################################################
