\name{lagrank-package}
\alias{lagrank-package}
\alias{lagrank}
\docType{package}
\title{Unit-Root Tests from Lag Pairs and for Series with Breaks}
\description{
Unit-root tests obtained by applying Johansen's cointegration rank test to a series paired with its
own lag (Herranz, 2016), with versions for several series, tests that allow a break in the trend, a test
against threshold reversion, and the combination with the tests of Elliott, Rothenberg and Stock (1996).
}
\details{
Start with \code{\link{lagged_series_test}} for one series, \code{\link{joint_unit_root_test}} for several,
and \code{\link{break_test}} if the trend may have a break.

The tests differ in their null hypotheses, so two of them can disagree on the same series without either being wrong:
\itemize{
\item \code{\link{lagged_series_test}}, \code{\link{ers_lagged_test}} and \code{\link{ers_test}}: a unit root without a break. The first
two reject for roots below one and above one, the third for roots below one.
\item \code{\link{break_test}}: a unit root with or without one break in the trend.
\item \code{\link{za_test}}: a unit root without a break; a unit root with a break also leads to rejection.
\item \code{\link{threshold_test}}: a random walk without drift whose increments are independent and symmetric.
\item \code{\link{joint_unit_root_test}}: several random walks without cointegration, or with a stated number of stationary combinations.
}
Only \code{\link{lagged_series_test}} is the lagged-series test; please cite the others by their own sources. Choose the
test before looking at the results: reporting the one test of several that rejects gives a false-rejection rate above the stated level.

The guide is at
\code{system.file("guide", "lagrank-guide.pdf", package = "lagrank")}.
}
\author{
Edward Herranz.

Claude Fable 5.2 and Claude Opus 5.6 (Anthropic) were used for coding and drafting, under the author's
direction. ChatGPT 6.3 Astra (OpenAI) and Gemini 4 Neon (Google) were used for reviews. Responsibility for the content rests with the author.
}
\references{
Herranz, E. (2016). \emph{New Unit Root Tests to Decrease Spurious Results with Applications in
Finance and Temperature Anomalies}. PhD dissertation, George Mason University.

Herranz, E. (2017). Unit root tests. \emph{WIREs Computational Statistics} 9(3), e1396.
\doi{10.1002/wics.1396}.

Herranz, E., Gentle, J. and Wang, G. (2017). Unit roots in time series with changepoints.
\emph{International Journal of Statistics and Probability} 6(6), 127--140. \doi{10.5539/ijsp.v6n6p127}.

Dickey, D.A. and Fuller, W.A. (1979). Distribution of the estimators for autoregressive time series with a
unit root. \emph{Journal of the American Statistical Association} 74, 427--431.

Elliott, G., Rothenberg, T.J. and Stock, J.H. (1996). Efficient tests for an autoregressive unit root.
\emph{Econometrica} 64(4), 813--836. \doi{10.2307/2171846}.

Johansen, S. (1995). \emph{Likelihood-Based Inference in Cointegrated Vector Autoregressive Models}.
Oxford University Press.
}
\keyword{package}
