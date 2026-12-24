\name{za_test}
\alias{za_test}
\alias{za_lagged_test}
\alias{hbpza_test}
\alias{segment_adf_test}
\alias{bai_perron}
\alias{print.lagrank_published}
\title{Zivot-Andrews test and the break procedures of Herranz (2016)}
\description{
\code{za_test} is the test of Zivot and Andrews (1992). \code{za_lagged_test} is Algorithm 2 of
Herranz (2016), which joins it with the lagged-series test. \code{hbpza_test} is the hybrid
Bai--Perron Zivot--Andrews test and \code{segment_adf_test} the hybrid Bai--Perron ADF procedure of
the same thesis; both are also in Herranz, Gentle and Wang (2017). \code{bai_perron} estimates the
break dates they use. For new work \code{\link{break_test}} is recommended.
}
\usage{
za_test(x, model = c("both", "level", "trend"), lags = 0, level = 0.05)
za_lagged_test(x, model = c("trend", "level", "both"), lags = 0, k = 3, p = 1,
               level = 0.05, cutoff = 20.09299)
hbpza_test(x, h = 0.15, level = 0.05)
segment_adf_test(x, lags = 0, h = 0.15, level = 0.05)
bai_perron(x, h = 0.15, max_breaks = 5)
}
\arguments{
\item{x}{numeric series without missing values.}
\item{model}{what may break under the alternative.}
\item{lags}{number of lagged differences.}
\item{level}{level: 0.01, 0.05 or 0.10 where published critical values are used; from 0.001 to below 0.999 for \code{segment_adf_test}.}
\item{k, p}{settings of \code{\link{lagged_series_test}}.}
\item{cutoff}{value above which the lagged-series statistic rejects; the thesis uses 20.09299. A finite number, not negative.}
\item{h}{shortest segment as a share of the sample, above 0 and at most 0.5.}
\item{max_breaks}{largest number of breaks considered, a whole number (0 or more).}
}
\details{
\code{za_test} takes the smallest Dickey--Fuller t-ratio over all break dates. Its null hypothesis has
no break. When a break accompanies a unit root it rejects far too often, up to always for large
breaks; \code{za_lagged_test} rejects whenever \code{za_test} does and shares this fault.
The \code{statistic} is that of \code{za_test}, which a drift does not change. The lagged-series statistic is computed
with a constant only, as in the thesis, so a drift changes it and possibly the decision; a drift of about
\eqn{10^8} shocks per date is refused.

\code{bai_perron} fits \eqn{x_t} on a constant, a trend and \eqn{x_{t-1}} in segments, by dynamic
programming (Bai and Perron, 2003), and chooses their number by BIC. A date is the first observation
of the new regime. \code{hbpza_test} computes the Zivot--Andrews statistic (trend model, no lagged
differences) in every segment, using at most the first three dates, and averages them with weights
proportional to segment length. The critical values are those of Table 4 of the 2017 paper, simulated at
length 1000 for designs with 0, 1 and 2 breaks. The row is chosen here by the number of breaks
\emph{estimated}, and the last row also serves for three or more; those simulations do not cover this choice. The law of the statistic depends on the size of the break: in the guide's
simulations it rejected true unit roots in 0.3\% to 11\% of samples at the 5\% level.

\code{segment_adf_test} applies the Dickey--Fuller test with trend to every segment and labels it I(0)
or I(1). It describes the segments; it is not a test with a joint level, and its p-values ignore that
the dates were estimated from the same data. The p-values come from tables for lengths 50 to 2000. A shorter
segment is given the values for length 50, with a warning of class \code{lagrank_calibration_warning}.
}
\value{
\code{za_test}, \code{za_lagged_test} and \code{hbpza_test} return an object of class
\code{"lagrank_published"} with \code{statistic}, \code{critical}, \code{level}, \code{reject},
\code{breaks}, \code{details} and \code{note}. \code{segment_adf_test} returns a data frame with one row
per segment (\code{start}, \code{end}, \code{stat}, \code{p.value}, \code{order}). \code{bai_perron}
returns an integer vector of dates.
}
\references{
Bai, J. and Perron, P. (2003) Computation and analysis of multiple structural change models.
\emph{Journal of Applied Econometrics} \bold{18}, 1--22.

Herranz, E. (2016) \emph{New Unit Root Tests to Decrease Spurious Results with Applications in Finance
and Temperature Anomalies}. PhD dissertation, George Mason University.

Herranz, E., Gentle, J. and Wang, G. (2017) Unit roots in time series with changepoints.
\emph{International Journal of Statistics and Probability} \bold{6}(6), 127--140.
\doi{10.5539/ijsp.v6n6p127}

Zivot, E. and Andrews, D. W. K. (1992) Further evidence on the great crash, the oil-price shock, and
the unit-root hypothesis. \emph{Journal of Business and Economic Statistics} \bold{10}, 251--270.
}
\seealso{\code{\link{break_test}}}
\examples{
set.seed(1)
x <- as.numeric(stats::filter(rnorm(300), 0.3, "recursive")) + 30 * (1:300 > 180)
bai_perron(x)
hbpza_test(x)
segment_adf_test(x)
za_lagged_test(x)
}
