\name{threshold_test}
\alias{threshold_test}
\alias{print.lagrank_threshold}
\title{Random walk against reversion outside a band}
\description{
Tests a random walk without drift against a three-regime threshold autoregression (SETAR) in which the
series behaves like a random walk inside a band and is pulled back outside it.
}
\usage{
threshold_test(x, quantiles = seq(10, 45, 5) / 100, nsim = 999, level = 0.05,
               seed = NULL, signs = NULL)
}
\arguments{
\item{x}{numeric series without missing values, at least 50 observations.}
\item{quantiles}{values \eqn{q} for the band from the \eqn{q}-th to the \eqn{(1-q)}-th sample quantile of \eqn{x_{t-1}}.}
\item{nsim}{number of sign-flipped copies.}
\item{level}{level of the test.}
\item{seed}{optional seed; the generator state is restored afterwards.}
\item{signs}{optional matrix of \eqn{+1} and \eqn{-1}, one row per copy. The p-value is valid only if the rows are independent draws of independent fair signs, made without looking at the data; this is not checked. Meant for reproducing results, for example in Python.}
}
\details{
The differences are regressed on a constant, \eqn{\min(x_{t-1} - a, 0)} and \eqn{\max(x_{t-1} - b, 0)} for
each band \eqn{[a, b]}; the statistic is the largest F over the bands. Kapetanios and Shin (2006) study
Wald statistics of this kind and their limit laws. Here the p-value is the share of the \code{nsim + 1}
paths, the data and copies with randomly flipped differences, whose statistic is at least that of
the data. If the increments are independent and symmetric about zero, with variances that may change
over time, this p-value is valid in every sample size although the band was searched for. It is not valid with
drift or serially dependent increments.

The paths are ranked by the partial \eqn{R^2}, which orders fits as F does. With tied levels the two
regressors of a band can be linearly dependent; such a band scores zero on the data and on every copy. If
no band can be fitted the statistic is \code{NA}, the p-value is one and \code{note} says so.

The test gains over the Dickey--Fuller test when the pull outside a wide band is strong (47\%
against 16\% in one design of the guide) and gains nothing when it is weak. The F has two sides:
negative slopes mean reversion, positive ones explosive behaviour.
}
\value{
An object of class \code{"lagrank_threshold"} with \code{statistic}, \code{p.value}, \code{reject},
\code{level}, \code{band}, \code{slopes}, \code{nsim}, \code{note} and \code{data.name}.
}
\references{
Caner, M. and Hansen, B. E. (2001) Threshold autoregression with a unit root. \emph{Econometrica}
\bold{69}, 1555--1596. \doi{10.1111/1468-0262.00257}

Kapetanios, G. and Shin, Y. (2006) Unit root tests in three-regime SETAR models. \emph{Econometrics
Journal} \bold{9}, 252--278.
}
\examples{
set.seed(1)
x <- numeric(300)
for (t in 2:300) {
  v <- x[t - 1]
  x[t] <- (if (abs(v) <= 6) v else sign(v) * (6 + 0.4 * (abs(v) - 6))) + rnorm(1)
}
threshold_test(x, nsim = 199, seed = 1)
}
