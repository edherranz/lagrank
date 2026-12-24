\name{johansen_eigen}
\alias{johansen_eigen}
\alias{adf_tau}
\title{Johansen eigenvalues and Dickey-Fuller t-ratios}
\description{
\code{johansen_eigen} returns the eigenvalues of Johansen's reduced-rank regression: the squared
canonical correlations between differences and lagged levels after regression on deterministic
terms and lagged differences. \code{adf_tau} returns the (augmented) Dickey-Fuller t-ratio.
}
\usage{
johansen_eigen(Y, p = 0, det = "const", nobs = NULL)
adf_tau(x, lags = 0, det = "const", nobs = NULL)
}
\arguments{
\item{Y}{numeric matrix of levels, series in columns.}
\item{x}{numeric vector of levels.}
\item{p, lags}{number of lagged differences.}
\item{det}{\code{"none"}, \code{"const"} or \code{"trend"}.}
\item{nobs}{if given, only the last \code{nobs} rows of the regression are used; it is an error to ask for more rows than there are.}
}
\details{
Each series is centred (when a constant is fitted) and scaled before the regressions, which are
solved by QR; the results do not depend on the origin or the unit of the data. Both functions stop
with an error when there are not more observations than coefficients, when the regressors are
collinear to working precision, or (for \code{adf_tau}) when the residual variance is zero.
The eigenvectors returned by \code{johansen_eigen} are in the units of the data.
}
\value{
\code{johansen_eigen}: a list with \code{eigenvalues} (decreasing), \code{vectors} and \code{nobs}.
\code{adf_tau}: a list with \code{t}, \code{slope}, \code{df} and \code{nobs}.
}
\examples{
set.seed(3)
Y <- apply(matrix(rnorm(600), 300, 2), 2, cumsum)
johansen_eigen(Y, p = 1)$eigenvalues
adf_tau(Y[, 1], lags = 2)$t
}
\keyword{ts}
