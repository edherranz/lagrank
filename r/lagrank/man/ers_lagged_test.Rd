\name{ers_lagged_test}
\alias{ers_lagged_test}
\alias{print.lagrank_ers_lagged}
\alias{ers_test}
\alias{print.lagrank_ers}
\alias{signed_root}
\alias{gls_detrend}
\alias{ers_critical_values}
\title{The ERS-lagged-series unit-root test}
\description{
\code{ers_lagged_test} joins a test of Elliott, Rothenberg and Stock (1996, "ERS"), which looks at
the lower tail (roots below one), with the lagged-series statistic, which looks at the upper tail
(roots above one) (Herranz, 2016, Section 2.3). \code{ers_test} gives the ERS point-optimal P-test and the DF-GLS
test on their own. \code{signed_root} gives the lagged-series statistic a sign.
\code{gls_detrend} and \code{ers_critical_values} are the ingredients.
}
\usage{
ers_lagged_test(x, k = 3, p = 1, det = "const", ers = c("ptest", "dfgls"),
                lags = "bic", max_lags = 4, level = 0.05, right_share = 0.2,
                rule = c("calibrated", "thesis"), det_lagged = NULL,
                cutoff = 20.09299, pvalue = c("table", "simulate"),
                nsim = 2000, seed = NULL)
ers_test(x, type = c("ptest", "dfgls"), det = "const", lags = "bic",
         max_lags = 4, pvalue = c("table", "simulate"), nsim = 2000, seed = NULL)
signed_root(x, k = 3, p = 1, det = "const")
gls_detrend(x, det = "const")
ers_critical_values(type = c("ptest", "dfgls"), det = "const", nobs = 2000)
}
\arguments{
\item{x}{numeric vector, the series in levels, without missing values.}
\item{k, p}{lag and number of lagged differences of the lagged-series statistic, as in \code{\link{lagged_series_test}}.}
\item{det}{deterministic terms of the ERS test: \code{"const"} or \code{"trend"} (constant and linear trend). For \code{signed_root} also \code{"none"}.}
\item{ers, type}{\code{"ptest"} (point-optimal statistic) or \code{"dfgls"} (Dickey-Fuller t-ratio of the GLS-detrended series).}
\item{lags, max_lags}{number of lagged differences in the ERS test, or \code{"bic"} to choose it in \code{0:max_lags}.}
\item{level}{overall level of the combined test, strictly between 0 and 1.}
\item{right_share}{share of the level given to the upper tail (calibrated rule), strictly between 0 and 1.}
\item{rule}{\code{"calibrated"} or \code{"thesis"}; see Details.}
\item{det_lagged}{deterministic terms of the lagged-series statistic. Default: the same as \code{det}.}
\item{cutoff}{fixed cutoff for the lagged-series statistic in the thesis rule: a finite number, not negative.}
\item{pvalue}{\code{"table"}: tabulated null laws for the length of the series, available from length 50. \code{"simulate"}: \code{nsim} Gaussian random walks of the same length, with the same settings.}
\item{nsim, seed}{number of simulated series and an optional seed. \code{nsim} must be large enough to resolve the smallest tail level: \code{(nsim + 1) * level * min(right_share, 1 - right_share) >= 1}. The random number stream of the session is restored afterwards when a seed is given.}
\item{nobs}{series length for which critical values are wanted.}
}
\details{
\emph{ERS tests.} With \eqn{a = 1 + c/L} (\eqn{c = -7} for a constant, \eqn{-13.5} for a constant
and trend, \eqn{L} observations), the series and the deterministic terms are quasi-differenced and
regressed on each other (\code{gls_detrend}); \eqn{S(a)} and \eqn{S(1)} are the residual sums of
squares of that regression at \eqn{a} and at 1. The P-test statistic is
\eqn{[S(a) - a S(1)] / \hat\omega^2}, where \eqn{\hat\omega^2 = s^2 / (1 - \sum_i \hat a_i)^2} comes
from the regression of \eqn{\Delta x_t} on \eqn{x_{t-1}}, the deterministic terms and the lagged
differences. The DF-GLS statistic is the Dickey-Fuller t-ratio, without deterministic terms, of
the detrended series. Both reject for small values. Both are unchanged when a constant (and, with
\code{det = "trend"}, a linear trend) is added to the series. The DF-GLS statistic agrees with
\code{ur.ers} of package \pkg{urca} to rounding error. The P-test differs from \code{ur.ers} in the
estimate \eqn{\hat\omega^2}: \pkg{urca} leaves the trend out of that regression, so its P-test with
a trend changes when a linear trend is added to the data.

\emph{Signed root.} \code{signed_root} returns \eqn{\mathrm{sign}(t)\sqrt{LR}}, where \eqn{LR} is the
lagged-series statistic and \eqn{t} the t-ratio of the Dickey-Fuller regression with
\eqn{k + p} lagged differences on the same observations. Under the null it has the limit law of
the Dickey-Fuller t-ratio (written proof for independent, identically distributed increments
with a finite fourth moment, a constant and any fixed \code{p}; not machine-checked). A root above one puts it
in the upper tail. With \code{p = k - 1}, \eqn{LR = n \log(1 + t^2/\nu)} and the signed root is an
increasing function of \eqn{t}. The function stops if the regression that supplies the sign
cannot be estimated. The equivalence holds under the null; it does not say that the signed root
and the right-tailed augmented Dickey-Fuller test have the same power or decide alike on every
sample (in the simulations of the guide they decided alike on more than 99\% of paths).

\emph{Rules.} With \code{rule = "calibrated"} the unit root is rejected in the lower tail if the
ERS p-value is at most \code{(1 - right_share) * level}, and in the upper tail if the upper-tail
p-value of the signed root is at most \code{right_share * level}. The combined p-value is
\eqn{\min\{1,\; p_{left}/(1 - w),\; p_{right}/w\}} with \eqn{w} = \code{right_share}. If each of the
two p-values is valid (at most \eqn{u} with probability at most \eqn{u} under the null), the size
is at most \code{level}; whether they are valid depends on how they are computed, see
Calibration. \code{tail} reports which tail rejected. A rejection in the upper tail means that
the signed root is above its upper critical value. With a trend that value is negative (with a constant it is about
0.6 at 1\% and -0.1 at 5\%), so a rejection is not by itself evidence of an explosive root.

With \code{rule = "thesis"} (Algorithm 1 of Herranz, 2016) the unit root is kept if the ERS test
does not reject at \code{level} and the lagged-series statistic is below \code{cutoff}. The
statistic is used without its sign and the cutoff is fixed, so this rule has no stated size, no
combined p-value, and its second branch can reject in either tail. The thesis tables use
\code{det = "trend"} with \code{det_lagged = "const"}.

The upper tail of the calibrated rule is valid with \code{det_lagged = "const"} only if the
series has no drift under the null; with drift use \code{"trend"} for both.

\emph{Calibration.} The tabulated laws are for Gaussian random walks without lagged differences,
at lengths 50, 100, 200, 500 and 2000, interpolated in the reciprocal of the length. They are
approximations when lagged differences are fitted and in short series, and the bound on the size
then holds only approximately: with a trend and the lag chosen by BIC, the calibrated rule
rejected 11\% of Gaussian random walks at length 50 and 6.6\% at length 100 at the nominal 5\%,
and about 5\% at length 200. Tabulated p-values are refused below length 50, come with a warning
of class \code{lagrank_calibration_warning} below length 100 (below 200 when a trend is fitted),
are censored to \eqn{[0.001, 0.999]}, and are refused when a tail level is below 0.001.

With \code{pvalue = "simulate"} both statistics are recomputed, with the same settings including
the lag selection, on \code{nsim} Gaussian random walks of the same length. Each tail p-value is
then a Monte Carlo p-value that is valid for Gaussian random walks at that length, and the size
of the calibrated rule is at most \code{level} for Gaussian random walks (between 4.6\% and 5.3\%
at lengths 25 to 200 in the simulations of the guide). For other increment
distributions and for serially dependent increments it is an approximation. The \code{ers}
component of a simulated result carries the simulated p-value. The fixed cutoff of the thesis
rule is not changed by simulation.
}
\value{
\code{ers_lagged_test}: an object of class \code{"lagrank_ers_lagged"} with components
\code{decision}, \code{unit.root} (\code{TRUE} if the unit root is not rejected), \code{tail}
(\code{"lower"}, \code{"upper"} or \code{NA}), \code{p.value}, \code{p.left}, \code{p.right},
\code{ers} (the result of \code{ers_test}, with the same p-value as \code{p.left}),
\code{lagged.statistic}, \code{signed.root}, \code{adf.t} and the settings.

\code{ers_test}: an object of class \code{"htest"} with the statistic, the number of lags used,
the p-value and \code{critical.values}.

\code{signed_root}: a list with \code{statistic}, \code{adf.t}, \code{adf.slope}, \code{adf.lags},
\code{root}, \code{nobs} and \code{df}.

\code{gls_detrend}: a list with \code{detrended}, \code{a}, \code{coef}, \code{ssr.a} and \code{ssr.1}.

\code{ers_critical_values}: the 10\%, 5\% and 1\% critical values.
}
\references{
Elliott, G., Rothenberg, T. J. and Stock, J. H. (1996). Efficient tests for an autoregressive unit
root. \emph{Econometrica} 64(4), 813--836.

Herranz, E. (2016). \emph{New Unit Root Tests to Decrease Spurious Results with Applications in
Finance and Temperature Anomalies}. PhD dissertation, George Mason University.

Rothenberg, T. J. and Stock, J. H. (1997). Inference in a nearly integrated autoregressive model
with nonnormal innovations. \emph{Journal of Econometrics} 80(2), 269--286.
}
\seealso{\code{\link{lagged_series_test}}, \code{\link{joint_unit_root_test}}}
\examples{
set.seed(1)
walk <- cumsum(rnorm(200))
ers_lagged_test(walk)

below_one <- as.numeric(arima.sim(list(ar = 0.8), 200))    # root 0.8
ers_lagged_test(below_one)

above_one <- numeric(200)                                  # root 1.03
for (t in 2:200) above_one[t] <- 1.03 * above_one[t - 1] + rnorm(1)
ers_lagged_test(above_one)
ers_lagged_test(above_one, rule = "thesis")

ers_test(below_one, type = "dfgls", det = "trend")
signed_root(above_one, k = 3, p = 2)$root
ers_lagged_test(walk[1:40], pvalue = "simulate", nsim = 199, seed = 1)$p.value
}
\keyword{ts}
\keyword{htest}
