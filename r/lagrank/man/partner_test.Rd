\name{partner_test}
\alias{partner_test}
\alias{ma_weights}
\alias{lag_weights}
\alias{first_eigenvalue_test}
\alias{rolling_lagged_test}
\alias{print.lagrank_rolling}
\alias{alternating_root_test}
\title{Extensions: other partners, first-eigenvalue test, rolling windows, root at -1}
\description{
\code{partner_test} pairs a series with a weighted average of its own past in place of a single
lag. \code{first_eigenvalue_test} tests whether the increments of a unit-root series are
independent Gaussian noise. \code{rolling_lagged_test} computes the lagged-series statistic and
its tail on rolling windows. \code{alternating_root_test} tests for a unit root at -1.
}
\usage{
partner_test(x, weights, p = 0, det = c("const", "none", "trend"),
             pvalue = c("asymptotic", "simulate"), nsim = 2000, seed = NULL)
ma_weights(m)
lag_weights(k)
first_eigenvalue_test(x, k = 3, p = 1, det = c("const", "none", "trend"),
                      nsim = 2000, seed = NULL)
rolling_lagged_test(x, window = 100, step = 1, k = 3, p = 1,
                    det = c("const", "none", "trend"), nsim = 0, seed = NULL)
alternating_root_test(x, k = 3, p = 1, det = c("const", "none", "trend"),
                      pvalue = c("asymptotic", "simulate"), nsim = 2000, seed = NULL)
}
\arguments{
\item{x}{numeric vector, the series in levels.}
\item{weights}{a finite vector of weights on lags 1, 2, ... of the series; they must sum to one.}
\item{m, k}{length of the moving average; the single lag.}
\item{p}{number of lagged differences. For \code{partner_test}, smaller than the largest lag carrying weight; for \code{first_eigenvalue_test}, smaller than \code{k - 1}.}
\item{det}{unrestricted deterministic terms.}
\item{pvalue, nsim, seed}{as in \code{\link{lagged_series_test}}. For \code{rolling_lagged_test}, \code{nsim > 0} requests simulated family-wise p-values.}
\item{window, step}{window length and distance between the ends of successive windows, in observations. The first window ends at observation \code{window}.}
}
\details{
\emph{Partners.} If finitely many weights sum to one, \eqn{x_t - \sum_j w_j x_{t-j}} is a finite
combination of increments and is stationary under a unit root, as \eqn{x_t - x_{t-k}} is. In
simulations with independent increments the statistic had the squared Dickey-Fuller law for
moving-average partners and stayed close to the squared Dickey-Fuller t-ratio path by path. This
is proved for a single lag (\code{lag_weights(k)}, which reproduces
\code{lagged_series_test}) and, for \code{p = 0}, for any fixed weights (see the guide). The sign reported with the result comes from the Dickey-Fuller
regression with (largest lag) + \code{p} lagged differences.

\emph{First eigenvalue.} Under a unit root with independent, identically distributed increments the
first eigenvalue of the lag pair tends to \eqn{1/(k - p)}. \code{first_eigenvalue_test} rejects
when it is far from that value. Its null hypothesis is a Gaussian random walk: the p-value is
simulated from Gaussian random walks of the same length. Uncorrelated increments are not enough
for the limit \eqn{1/(k - p)} (a mixture of two moving averages with opposite signs has
uncorrelated increments and limits 0.75 and 0.30 for \code{k = 3}, \code{p = 1}), and the test
over-rejects under conditional heteroskedasticity. With \code{p = 1} its power against first-order
autocorrelation was comparable to or higher than that of the Ljung-Box and variance-ratio tests
in simulations. With \code{p = 0} it has almost no power against negative autocorrelation.

\emph{Rolling windows.} Each window is tested separately. The tail of a window is the sign of the
Dickey-Fuller t-ratio with \eqn{k + p} lagged differences in that window, the same convention as
in \code{\link{lagged_series_test}}. \code{sup} holds the largest statistic among windows in the
upper tail (positive slope) and among windows in the lower tail, and \code{p.sup} their
family-wise p-values over all windows, simulated from Gaussian random walks when \code{nsim > 0}.
Each of the two p-values covers one tail; to watch both, use half the level for each. Per-window
critical values do not allow for repeated testing. In simulations one-sided rolling Dickey-Fuller
tests detected both kinds of episode more often and sooner; the procedure is provided for
completeness.

\emph{Root at -1.} If \eqn{x_t = -x_{t-1} + e_t}, then \eqn{(-1)^t x_t} has a unit root at 1, and
\code{alternating_root_test} applies \code{lagged_series_test} to it. The level of \eqn{x} (with
\code{det = "trend"} its linear trend) is subtracted first, because a level \eqn{a} would become the term
\eqn{a(-1)^t}, which a constant does not remove; with \code{det = "none"} the series is taken as it is. The level is
estimated together with a term \eqn{(-1)^t}, so the starting value does not matter either, and the limit law is unchanged (see
the guide). Simulated p-values treat each simulated series in the same way as \code{x}. The plain test rejects such a
series. A seasonal random walk \eqn{x_t = x_{t-s} + e_t}, which has a root at 1 and further unit
roots, is also rejected by the plain test unless the regression contains at least \eqn{s - 1}
lagged differences (\eqn{2k - 1 \ge s - 1} with \code{p = k - 1}).
}
\value{
\code{partner_test} and \code{alternating_root_test}: an object of class
\code{c("lagrank_test", "htest")}. \code{first_eigenvalue_test}: an \code{htest}.
\code{rolling_lagged_test}: an object of class \code{"lagrank_rolling"} with a data frame
\code{windows} (end, statistic, tau, slope, sign.t, tail), \code{sup} and \code{p.sup} (each with elements \code{upper} and \code{lower}).
\code{ma_weights}, \code{lag_weights}: numeric vectors.
}
\examples{
set.seed(4)
x <- cumsum(rnorm(300))
partner_test(x, ma_weights(5), p = 1)$p.value
u <- as.numeric(arima.sim(list(ar = 0.5), 300))
first_eigenvalue_test(cumsum(u), nsim = 200, seed = 1)$p.value
z <- x; for (t in 251:300) z[t] <- 1.04 * z[t - 1] + rnorm(1)
rolling_lagged_test(z, window = 100, step = 25)
}
\keyword{ts}
\keyword{htest}
