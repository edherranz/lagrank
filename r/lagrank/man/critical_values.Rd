\name{critical_values}
\alias{critical_values}
\alias{pvalue_from_table}
\alias{simulate_null}
\title{Critical values, p-values and null simulation}
\description{
Asymptotic critical values and p-values from simulated limit laws, and simulation of the null
distribution at a given series length.
}
\usage{
critical_values(m = 1, det = "const")
pvalue_from_table(stat, m = 1, det = "const")
simulate_null(length, k = 3, p = 1, det = "const", nsim = 2000, seed = NULL)
}
\arguments{
\item{m}{number of common trends (1 for the single-series test).}
\item{det}{deterministic terms; tables exist for \code{"const"} with \code{m} from 1 to 6, and for \code{"none"} and \code{"trend"} with \code{m = 1}.}
\item{stat}{value of the test statistic.}
\item{length}{length of the simulated series.}
\item{k, p}{lag and number of lagged differences.}
\item{nsim}{number of simulated Gaussian random walks.}
\item{seed}{optional seed; the generator state is restored afterwards.}
}
\details{
The limit law for \eqn{m} common trends is that of
\eqn{\mathrm{tr}\{\int dW F' (\int F F')^{-1} \int F dW'\}}{tr(int dW F' (int F F')^-1 int F dW')}
with \eqn{W} an \eqn{m}-dimensional Brownian motion and \eqn{F} its version corrected for the
deterministic terms. For \eqn{m = 1} this is the law of the squared Dickey-Fuller t-ratio, and
the critical values are quantiles of that squared law, to which both tails of the t-ratio
contribute. The tables come from 2,000,000 replications for \eqn{m = 1} and 500,000 for
\eqn{m = 2, \dots, 6}, on grids of 1,000 and 4,000 steps extrapolated to the limit. P-values are interpolated and censored to
\eqn{[0.001, 0.999]}: a tabulated p-value of 0.001 means "at most 0.001". \code{\link{format_pvalue}}
writes such a value as \code{"<= 0.001"}. Tests at levels below 0.001 need simulated p-values.
}
\value{
\code{critical_values}: named vector of 10\%, 5\% and 1\% critical values.
\code{pvalue_from_table}: a p-value. \code{simulate_null}: a list with the simulated
statistics and first eigenvalues.
}
\examples{
critical_values()            # with a constant: close to 2.57^2, 2.86^2, 3.43^2
critical_values(det = "none") # not close to 1.62^2, 1.94^2, 2.56^2: the upper tail counts
pvalue_from_table(8.18)
s <- simulate_null(200, nsim = 200, seed = 1)
quantile(s$statistic, 0.95)
}
\keyword{distribution}
