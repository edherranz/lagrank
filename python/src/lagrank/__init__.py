"""lagrank: unit-root tests from lag pairs and for series with breaks.

The lagged-series test of Herranz (2016) is `lagged_series_test`. The tests for breaks, the ERS tests and the threshold test
have other null hypotheses; the README and the guide compare them.

Author: Edward Herranz. Claude Fable 5.2 and Claude Opus 5.6 (Anthropic) were used for coding and drafting,
ChatGPT 6.3 Astra (OpenAI) and Gemini 4 Neon (Google) for reviews.

References: Herranz (2016), PhD dissertation, George Mason University; Herranz (2017), doi:10.1002/wics.1396;
Herranz, Gentle and Wang (2017), doi:10.5539/ijsp.v6n6p127.
"""
from .core import (CalibrationWarning, LaggedSeriesResult, SingularRegressionError, StackedRankResult, adf_tau, critical_values,
                   format_pvalue, johansen_eigen, lagged_series_test, pvalue_from_table, simulate_null,
                   stacked_rank_test)
from .hybrid import (THESIS_CUTOFF, ERSLaggedResult, ERSResult, ers_critical_values, ers_lagged_test,
                     ers_test, gls_detrend, signed_root)
from .extras import (FirstEigenvalueResult, PartnerResult, RollingResult, alternating_root_test,
                     first_eigenvalue_test, lag_weights, ma_weights, partner_test, rolling_lagged_test)
from .joint import JointResult, joint_unit_root_test
from .breaks import (BreakTestResult, PublishedBreakResult, ThresholdResult, bai_perron, break_test, hbpza_test,
                     segment_adf_test, threshold_test, za_lagged_test, za_test)

__version__ = "0.8.6"
__all__ = ["lagged_series_test", "stacked_rank_test", "partner_test", "first_eigenvalue_test",
           "rolling_lagged_test", "alternating_root_test", "ma_weights", "lag_weights",
           "ers_lagged_test", "ers_test", "signed_root", "gls_detrend", "ers_critical_values",
           "joint_unit_root_test", "JointResult",
           "break_test", "za_test", "za_lagged_test", "hbpza_test", "segment_adf_test", "bai_perron", "threshold_test",
           "BreakTestResult", "PublishedBreakResult", "ThresholdResult",
           "ERSResult", "ERSLaggedResult", "THESIS_CUTOFF", "CalibrationWarning", "SingularRegressionError", "format_pvalue",
           "johansen_eigen", "adf_tau", "critical_values", "pvalue_from_table", "simulate_null",
           "LaggedSeriesResult", "StackedRankResult", "PartnerResult", "FirstEigenvalueResult", "RollingResult"]
