\name{break_test}
\alias{break_test}
\alias{print.lagrank_break}
\title{Unit-root test that allows a break in the trend}
\description{
Tests for a unit root when the level, or the level and the slope, of the series may break once at
an unknown date, under the null as well as under the alternative. With several series the date is
common and the null is that all are random walks without cointegration.
}
\usage{
break_test(Y, model = c("both", "level"), lags = "aic", date = "null",
           trim = 0.15, nsim = 499, level = 0.05, seed = NULL, signs = NULL)
}
\arguments{
\item{Y}{a numeric series, or a matrix with observations in rows and series in columns. With the default settings a
single series needs at least 67 observations; with \code{lags = 0} or \code{lags = 1} it needs 30.}
\item{model}{\code{"both"}: level and slope may break. \code{"level"}: level only; more powerful when that is true, without power when the slope breaks.}
\item{lags}{number of lagged differences, or \code{"aic"} or \code{"bic"}, chosen under the null with at most \code{floor(8 * (T/100)^(1/4))} (half of that for several series).}
\item{date}{\code{"null"}: estimated from the differences. \code{"min"}: the date with the smallest statistic, the rule of Lee and Strazicich (one series only). Or a known date: the position of the first observation after the break.}
\item{trim}{share of the sample at each end where no break is looked for.}
\item{nsim}{number of bootstrap paths.}
\item{level}{level of the test.}
\item{seed}{optional seed; the generator state is restored afterwards.}
\item{signs}{optional matrix of \eqn{+1} and \eqn{-1}, one row per path and \code{T - 1} columns. The p-value is valid only if the rows are independent draws of independent fair signs, made without looking at the data; this is not checked. Meant for reproducing results, for example in Python.}
}
\details{
\emph{Statistic.} The differences are regressed on the differences of the broken trend (a constant,
an impulse at the break date and, for \code{"both"}, a step). The partial sums of the residuals are
the detrended series of Lee and Strazicich (2003, 2013), and the statistic is the t-ratio of its
lagged level in a Dickey--Fuller regression with the same dummies. For several series it is
Johansen's trace statistic for rank zero of the detrended system.

\emph{Break date.} By default the date is the one at which the dummies explain most of the
differences. It is therefore estimated under the null. Choosing the date by the significance of the
break terms follows Narayan and Popp (2010).

\emph{P-value.} The fitted null model (mean differences before and after the break, the jump, an
autoregression of order \code{lags}) is run again with each date's residuals multiplied by a random
sign (the deviation at the break itself stays zero, as in the fit), and the date and the automatic lag order are chosen anew on every path (the order stays fixed
with \code{date = "min"}). Wild bootstrap tests with a possible break are
due to Cavaliere, Harvey, Leybourne and Taylor (2011). The combination used here is supported by
simulation; no theorem is claimed for it. The p-value is an approximation.

If the autoregression fitted to the differences under the null is not stationary there are no valid
bootstrap paths. The test is then inconclusive: \code{p.value}, \code{p.value.upper} and
\code{reject} are \code{NA}, \code{note} gives the reason, and a warning is given.

A regression without full rank or with an exact fit, on the data at any candidate date or lag order or on any path, stops
the test with an error of class \code{"lagrank_singular_error"}. Values that differ by rounding count as ties in both tails.
With \code{date = "min"} the number of lagged differences chosen on the data is kept on all paths.

\emph{What the simulations show} (package guide). At the 5\% level the test rejected true unit
roots in 3\% to 7\% of samples of 100 to 500 observations for all break sizes tried, and
also with GARCH, a threefold jump of the standard deviation, heavy tails and skewness. A strong negative
moving average is not handled (8\% at coefficient -0.5, 14\% to 32\%
at -0.8, 200 observations). With
\code{lags = "bic"} the test has more power but rejects 14\% to 16\% at coefficient -0.5.

\emph{Limits.} One break. When there are two, a true unit root is not rejected too often in the
designs tried; power was not simulated and must be expected to be low.
}
\value{
An object of class \code{"lagrank_break"} with components \code{statistic}, \code{p.value} (against
stationarity around the broken trend), \code{p.value.upper} (the other tail, one series only),
\code{reject}, \code{level}, \code{break.date}, \code{model}, \code{date.rule}, \code{lags}, \code{lr}
(the t-ratio transformed to \eqn{n \log(1 + t^2/df)}{n log(1 + t^2/df)}; not the value of
\code{\link{lagged_series_test}} on the detrended series), \code{level.shift},
\code{slope.change} (estimated under the null), \code{series.stats} (one t-ratio per series, not
adjusted), \code{n}, \code{length}, \code{nsim} and \code{data.name}.
}
\references{
Cavaliere, G., Harvey, D. I., Leybourne, S. J. and Taylor, A. M. R. (2011) Testing for unit roots in
the presence of a possible break in trend and nonstationary volatility. \emph{Econometric Theory}
\bold{27}, 957--991.

Lee, J. and Strazicich, M. C. (2003) Minimum Lagrange multiplier unit root test with two structural
breaks. \emph{Review of Economics and Statistics} \bold{85}, 1082--1089.

Lee, J. and Strazicich, M. C. (2013) Minimum LM unit root test with one structural break.
\emph{Economics Bulletin} \bold{33}, 2483--2492.

Narayan, P. K. and Popp, S. (2010) A new unit root test with two structural breaks in level and slope
at unknown time. \emph{Journal of Applied Statistics} \bold{37}, 1425--1438.
\doi{10.1080/02664760903039883}
}
\seealso{\code{\link{za_test}} for the tests of Zivot and Andrews and of Herranz (2016),
\code{\link{joint_unit_root_test}} for several series without a break.}
\examples{
set.seed(1)
t <- 1:200
trend <- 5 * (t >= 121) + 0.8 * pmax(t - 120, 0)
break_test(cumsum(rnorm(200)) + trend, nsim = 199, seed = 1)       # unit root with a break
u <- as.numeric(stats::filter(rnorm(200), 0.6, "recursive"))
break_test(u + trend, nsim = 199, seed = 1)          # stationary around a broken trend
za_test(cumsum(rnorm(200)) + 3 * pmax(t - 120, 0))$reject  # rejects a true unit root
}
