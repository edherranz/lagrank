\name{lagged_series_test}
\alias{lagged_series_test}
\alias{print.lagrank_test}
\title{Lagged-series rank test for a unit root}
\description{
Two-sided unit-root test from Johansen's rank test applied to the pair \eqn{(x_t, x_{t-k})}
(Herranz, 2016). The null hypothesis is that \code{x} has a unit root. The test rejects when the
autoregressive root appears to differ from one in either direction.
}
\usage{
lagged_series_test(x, k = 3, p = 1, det = c("const", "none", "trend"),
                   pvalue = c("asymptotic", "simulate"), nsim = 2000, seed = NULL)
}
\arguments{
\item{x}{numeric vector, the series in levels, without missing values. A one-column matrix is accepted; a matrix with several columns is an error.}
\item{k}{lag used to form the pair, a positive integer.}
\item{p}{number of lagged differences in the regression, \code{0 <= p <= k - 1}, or \code{"max"} for \code{k - 1}.}
\item{det}{unrestricted deterministic terms: a constant (default), none, or a constant and a linear trend.}
\item{pvalue}{\code{"asymptotic"} uses the limit law of the squared Dickey-Fuller t-ratio; \code{"simulate"} uses Gaussian random walks of the same length.}
\item{nsim}{number of simulated series when \code{pvalue = "simulate"}, at least 1.}
\item{seed}{optional seed for the simulation; the state of the random number generator is restored afterwards.}
}
\details{
Let \eqn{Z_t = (x_t, x_{t-k})}. The differences \eqn{\Delta Z_t} and the lagged levels
\eqn{Z_{t-1}} are regressed on the deterministic terms and on \eqn{\Delta Z_{t-1}, \dots, \Delta Z_{t-p}}.
The statistic is \eqn{-T \log(1 - \lambda_2)}, where \eqn{\lambda_2} is the smallest squared canonical
correlation between the two sets of residuals. If \code{x} has a unit root, \eqn{x_t - x_{t-k}} is
stationary, the pair has one linearly independent stationary combination, and \eqn{\lambda_2} is of
order \eqn{1/T}.

\emph{Null law.} If the increments of \code{x} are independent and identically distributed with
a finite fourth moment, the statistic differs from the square of the Dickey-Fuller t-ratio computed on
the same observations by a term that vanishes in probability. The critical values are therefore
quantiles of the squared t-ratio. They are not the squares of one-sided Dickey-Fuller critical
values, because both tails of the t-ratio contribute: without deterministic terms the 5\% value is
4.12, against about 3.77, the square of -1.94. With a constant or a trend the upper tail is so thin that the
two agree to the accuracy of the tables. The limit is proved for \code{det = "const"} and every
fixed \code{p}; for \code{p = 0} and \code{p = 1} the proof is also machine-checked. The other deterministic
terms rest on simulation.

\emph{Which tail.} The statistic has no sign. \code{sign.t} is the t-ratio of the Dickey-Fuller
regression with \eqn{k + p} lagged differences on the same observations, and \code{direction}
names the tail of that t-ratio: the lower tail (negative slope) is where a root below one puts
the statistic, the upper tail (positive slope) where a root above one puts it. The label
describes the sample. It is not a diagnosis: other departures from the null, such as seasonal
unit roots or a root below \eqn{-1}, also produce rejections in one tail or the other.

\emph{Serially dependent increments.} With \code{p = k - 1} the statistic equals
\eqn{T \log(1 + t^2/\nu)} whenever the regressions have full rank, where \eqn{t} is the augmented
Dickey-Fuller t-ratio with \eqn{2k - 1} lagged differences and \eqn{\nu} its residual degrees of
freedom. The test is then an augmented Dickey-Fuller test and has that test's properties: its
size is right when the increments follow an autoregression of order at most \eqn{2k - 1}, and
not otherwise. With increments \eqn{e_t - 0.8 e_{t-1}} and 200 observations it rejected about a
quarter of unit-root series at the 5\% level with \code{k = 3}, \code{p = 2} (about 70\% with
the default \code{p = 1}). No fixed choice of \code{k} and \code{p} protects against serial
dependence of unknown form; see the guide for a table.

Under the null with independent increments the first eigenvalue tends to \eqn{1/(k - p)}.

\emph{Numerical conventions.} The statistic is unchanged when the series is multiplied by a
constant and, with a constant fitted, when a constant is added; the series is centred and scaled
before any regression, and regressions are solved by QR. The function stops when a regression
has no residual degrees of freedom or has lost rank to working precision. If the pair regression
fits exactly the statistic is \code{Inf} and a warning is given. Asymptotic p-values are read
from a table and reported within \eqn{[0.001, 0.999]}; the print method shows \code{<= 0.001} at
the boundary. The convention throughout the package is to reject when the p-value is at most the
level.

\emph{Short series.} The asymptotic p-values over-reject in short series, and a warning of class
\code{lagrank_calibration_warning} is given below length 100. \code{pvalue = "simulate"} is
exact for Gaussian random walks of the given length.
}
\value{
An object of class \code{c("lagrank_test", "htest")} with the usual \code{htest} components and
\item{eigenvalues}{the two eigenvalues.}
\item{first.eig.target}{\eqn{1/(k - p)}.}
\item{tau, slope}{Dickey-Fuller t-ratio and slope without lagged differences, on the same observations.}
\item{sign.t, sign.lags}{the t-ratio that gives the statistic its sign and the number of lagged differences in its regression, \eqn{k + p}; \code{NA} if that regression cannot be estimated.}
\item{direction}{tail of \code{sign.t} in which the statistic lies.}
\item{critical.values}{asymptotic 10\%, 5\% and 1\% critical values.}
\item{adf.identity}{for \code{p = k - 1}, the matching augmented Dickey-Fuller statistic.}
}
\references{
Herranz, E. (2016). \emph{New Unit Root Tests to Decrease Spurious Results with Applications in
Finance and Temperature Anomalies}. PhD dissertation, George Mason University.

Herranz, E. (2017). Unit root tests. \emph{WIREs Computational Statistics} 9(3), e1396.

Johansen, S. (1995). \emph{Likelihood-Based Inference in Cointegrated Vector Autoregressive Models}.
Oxford University Press.
}
\examples{
set.seed(1)
x <- cumsum(rnorm(300))                 # random walk: not rejected
lagged_series_test(x)
y <- as.numeric(arima.sim(list(ar = 0.7), 300))  # root 0.7: rejected in the lower tail
lagged_series_test(y)$p.value
z <- numeric(300); for (t in 2:300) z[t] <- 1.03 * z[t - 1] + rnorm(1)
lagged_series_test(z)$direction         # root 1.03: upper tail
lagged_series_test(x[1:60], pvalue = "simulate", nsim = 199, seed = 1)$p.value
}
\keyword{ts}
\keyword{htest}
