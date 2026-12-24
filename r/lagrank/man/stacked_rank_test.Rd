\name{stacked_rank_test}
\alias{stacked_rank_test}
\alias{print.lagrank_stacked}
\title{Rank test for several series stacked with their own lag}
\description{
Applies Johansen's trace test to \eqn{(Y_t, Y_{t-k})} for an \eqn{n}-dimensional series. Rank at
most \eqn{n + r} in the stacked system corresponds to at most \eqn{r} cointegrating relations among
the \eqn{n} series, that is, at least \eqn{n - r} common stochastic trends.
}
\usage{
stacked_rank_test(Y, k = 3, p = 1, level = 0.05,
                  pvalue = c("asymptotic", "simulate"), nsim = 1000, seed = NULL)
}
\arguments{
\item{Y}{numeric matrix, observations in rows and series in columns.}
\item{k}{lag used to stack the system.}
\item{p}{number of lagged differences, \code{0 <= p <= k - 1}, or \code{"max"}.}
\item{level}{level used for the sequential estimate of the rank; from 0.001 to below 0.999 with asymptotic p-values, which are censored there.}
\item{pvalue}{\code{"asymptotic"}: tabulated limit laws, available for up to six common trends. \code{"simulate"}: for the row with \eqn{m} common trends, the statistic for rank zero in systems of \eqn{m} independent Gaussian random walks of the same length.}
\item{nsim, seed}{number of simulated systems per row and an optional seed.}
}
\details{
An unrestricted constant is included. With \code{p = k - 1} the trace statistics equal Johansen's
trace statistics for \code{Y} itself with \eqn{2k - 1} lagged differences, whenever the
regressions have full rank. For \code{p < k - 1} the two are asymptotically equivalent in a
first-order model with independent shocks (written proof; not machine-checked); outside that
model they can differ by a large amount.

\emph{Calibration.} The tabulated laws are limits. With several series and a moderate number of
observations they over-reject: with four independent random walks and 200 observations, rank
zero was rejected in about 11\% of samples at the nominal 5\% level. A warning of class
\code{lagrank_calibration_warning} is given when there are fewer than \eqn{100 n} observations.
Simulated p-values are exact for the first row (\eqn{r = 0}) when the series are independent
Gaussian random walks; for later rows they are an approximation of the same kind as the tables.

\emph{Rank estimate.} \code{rank.estimate} is the first \eqn{r} that is not rejected at
\code{level}. The sequence stops at the first row without a p-value; the estimate is then
\code{NA} and \code{note} says why (the tables stop at six common trends; use
\code{pvalue = "simulate"}). If every row is rejected the estimate is \eqn{n}. Within the model
of integrated series this means no common trend, but series with roots above one are also
rejected at every rank, so the estimate must not be read as evidence of stationarity on its own.
}
\value{
An object of class \code{"lagrank_stacked"}: the eigenvalues, a data frame with one row per
\eqn{r} (statistic, tabulated 5\% critical value, p-value), \code{rank.estimate}, \code{level},
\code{pvalue.method} and \code{note}.
}
\seealso{\code{\link{joint_unit_root_test}} for one two-sided test of the hypothesis that all series are random walks without cointegration.}
\examples{
set.seed(2)
w <- cumsum(rnorm(400))
Y <- cbind(w + rnorm(400), 0.5 * w + rnorm(400))   # one common trend
stacked_rank_test(Y)
stacked_rank_test(Y, pvalue = "simulate", nsim = 99, seed = 1)$table
}
\keyword{ts}
\keyword{multivariate}
