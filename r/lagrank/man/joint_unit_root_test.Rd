\name{joint_unit_root_test}
\alias{joint_unit_root_test}
\alias{print.lagrank_joint}
\title{Joint two-sided test for several series}
\description{
One test, at one level, about \eqn{n} series taken together. It combines a rank statistic for
the whole system with the largest and the smallest signed lagged-series root among the series,
so that it reacts to a further stationary combination of the series, to a root above one and to
a root below one. Three questions can be asked: whether all series are random walks with no
cointegration (\code{rank = 0}, the default); whether there are \code{rank} stationary
combinations and no more, the remaining trends being random walks; and which single series are
responsible, by p-values adjusted for all series and both tails. \code{weights} shares the level
between the three departures.
}
\usage{
joint_unit_root_test(Y, k = 3, p = 1, vector = c("direct", "stack", "none"), lags = NULL,
                     nsim = 499, level = 0.05, seed = NULL, signs = NULL, names = NULL,
                     rank = 0, null_lags = NULL, weights = NULL,
                     series_pvalue = c("paths", "table"))
}
\arguments{
\item{Y}{numeric matrix, observations in rows and series in columns, without missing values.}
\item{k, p}{lag and number of lagged differences of the signed roots (and of the stack), as in \code{\link{signed_root}}.}
\item{vector}{the system statistic. \code{"direct"} (default): Johansen's trace statistic for the null rank on the series themselves, with a constant and \code{lags} lagged differences. \code{"stack"}: the trace statistic of the lag stack \eqn{(Y_t, Y_{t-k})} for rank at most \eqn{n + } \code{rank}, as in \code{\link{stacked_rank_test}}. \code{"none"}: signed roots only.}
\item{lags}{number of lagged differences in the direct system statistic. Default: the same number as \code{p}.}
\item{nsim}{number of reference paths, at least \code{1/level - 1}.}
\item{level}{level of the test and of the flags for single series.}
\item{seed}{optional seed; the generator state is restored afterwards.}
\item{signs}{optional matrix of \eqn{+1} and \eqn{-1} with one row per reference path and \code{nrow(Y) - 1} columns, used in place of random signs. The p-value is valid only if the rows are independent draws of independent fair signs, made without looking at the data; this is not checked. Meant for reproducing results, for example in Python.}
\item{names}{optional labels for the series; default: the column names of \code{Y}.}
\item{rank}{the number \eqn{r} of stationary combinations under the null hypothesis, \eqn{0 \le r < n}. Default 0.}
\item{null_lags}{number of lagged differences in the model that generates the reference paths. Default: 0 when \code{rank = 0}, otherwise the same as \code{lags}. With \code{rank = 0} and \code{null_lags = 0} the reference paths are common sign flips of the differences; otherwise they come from a model fitted under the null hypothesis.}
\item{weights}{how the level is shared between the three departures: three non-negative numbers in the order system statistic, upper tail, lower tail, or a named vector with names among \code{"vector"}, \code{"upper"}, \code{"lower"} (names left out keep weight one). Only the ratios matter. Equal by default; zero leaves a departure out. Choose the weights before looking at the data.}
\item{series_pvalue}{how the p-values for single series are obtained: \code{"paths"} (default) from the reference paths, or \code{"table"} from the tabulated law of the Dickey--Fuller t-ratio with a Bonferroni adjustment. See Details, question 3.}
}
\details{
\emph{Statistic.} Three statistics are computed on the data: the system statistic \eqn{J}, the
largest signed root \eqn{\max_j R_j} and minus the smallest, \eqn{-\min_j R_j}, where \eqn{R_j} is
the signed lagged-series root of series \eqn{j}. The same three are computed on \code{nsim}
reference paths. Each statistic is replaced by its tail share \eqn{s}, the share of the \code{nsim + 1}
paths, itself included, on which it is at least as large; the test statistic of a path is the smallest of \eqn{s_i/w_i} over the three
statistics, where \eqn{w_i} are the weights, and the p-value is the share of the \code{nsim + 1}
paths whose test statistic is at most the observed one. With equal weights this is the largest
of the three, the most extreme. A departure with twice the weight of another is given twice its share
of the level.

\emph{Question 1: random walks without cointegration} (\code{rank = 0, null_lags = 0}). The
reference paths are copies of the data in which the differences of all series at each date are
multiplied by one random sign and cumulated again. Suppose \eqn{Y_t = Y_{t-1} + e_t} where the
joint law of \eqn{(e_1, \dots, e_T)} is unchanged when any subset of the vectors \eqn{e_t} is
multiplied by \eqn{-1}. This holds when the \eqn{e_t} are independent over time and each is
symmetric about zero, with any dependence between the series at a date and with variances that
may change over time; it also holds for conditionally symmetric volatility models such as
Gaussian GARCH. Then the observed path and its copies are exchangeable and the p-value is valid
in finite samples: the probability that it is at most \eqn{\alpha} is at most \eqn{\alpha}. No
covariance matrix has to be estimated or assumed. The argument fails, and the test can then
reject at any rate although every series has a unit root, when the series have drift, when the
differences are serially dependent, or when the shocks are not symmetric.

\emph{Question 2: a given number of stationary combinations} (\code{rank = r}, or \code{rank = 0}
with \code{null_lags >= 1}). The model
\deqn{\Delta Y_t = \alpha(\beta' Y_{t-1} + \rho) + \sum_{i=1}^{q} \Gamma_i \Delta Y_{t-i} + \varepsilon_t}{dY[t] = alpha (beta' Y[t-1] + rho) + sum_i Gamma_i dY[t-i] + e[t]}
with \eqn{\alpha} and \eqn{\beta} of \eqn{r} columns and \eqn{q =} \code{null_lags} is fitted to
the standardized series by reduced-rank regression (for \eqn{r = 0} the first term is absent). A
reference path is obtained by multiplying the residual vectors by one random sign per date and
running the fitted model forward from zero. This is the restricted wild bootstrap of Cavaliere,
Rahbek and Taylor (2012, 2014) for Johansen's trace statistic, with signs as multipliers and
residuals not recentred, so that for \eqn{r = 0}, \eqn{q = 0} it is the sign-flip test. The
system statistic is the trace statistic for the hypothesis of rank \eqn{r} against a larger
rank. The cited papers prove asymptotic validity of their bootstrap for the trace statistic;
the two changes, the signed roots and the combination are not covered by their theorems, and the
evidence for the procedure as implemented is simulation. The p-value is an approximation, unlike
that of question 1. In the simulations of the guide the test rejected 1.5\% to 4\% of systems with one stationary
combination at the 5\% level, and 2\% of systems with none when \code{rank = 1} was tested: it
does not detect that there are fewer stationary combinations than stated.

If the fitted model has a root outside the unit circle (modulus above \eqn{1 + 10^{-6}}, the
\eqn{n - r} unit roots apart), reference paths from it would be explosive. The result is then
inconclusive: \code{p.value} and \code{reject} are \code{NA}, no series is flagged and \code{note}
says so. This is not evidence against the null: when the stationary dynamics are close to a unit root an
unstable estimate is common although the null is true. A warning is given too.

A regression without full rank, or with an exact fit, on the data or on any reference path stops the test with an
error of class \code{"lagrank_singular_error"}: the paths can then not be ranked. No path is dropped or given a value.

\emph{Question 3: which series.} \code{series} holds, for every series, the signed root and a
p-value for each tail, adjusted for all series and both tails; \code{flagged} lists those at
most \code{level}. The tails carry the weights of the two departures, and a tail with weight
zero is left out. A stationary combination of several series belongs to no single series and is
never flagged. There are two ways to obtain the p-values.

\code{series_pvalue = "paths"} uses the reference paths and the single-step min-p method
(Westfall and Young, 1993). With sign flips, and for the series whose own differences satisfy
the condition of question 1, the probability of flagging any of them is at most \code{level}
whatever the other series do, because the statistic of a series depends on that series alone.
Its weakness is a series that grows fast: the sign-flipped copies of such a series inherit its
growing differences, their signed roots have a heavy upper tail, and the series is then seldom
flagged. In the simulations of the guide (four series, 205 observations) a series with root
1.02 was flagged in 91\% of samples, with root 1.05 in one sample in six, and with root 1.10 in
almost none. The same holds for the joint test when all the weight is put on the
upper tail; the system statistic does not have this weakness, which is one reason to keep it.

\code{series_pvalue = "table"} uses the tabulated law of the Dickey--Fuller t-ratio for each
signed root and a Bonferroni adjustment over the series and tails in use (weighted when the
tail weights differ). It is valid asymptotically when the increments of a series are
independent with constant variance, whatever the dependence between the series; it is not
exact, it is not robust to changing variances, and tabulated p-values are censored at 0.001, so
that with \eqn{n} series, equal weights and both tails no adjusted p-value is below \eqn{0.002 n}. A \code{level} that
cannot be reached for this reason is an error. Its power grows with the
distance of the root from one. In the same simulations it flagged a random walk in 3\% to 5\%
of systems at the 5\% level when the variance was constant and in 11.5\% when the standard
deviation doubled in mid-sample, where the reference paths gave 2.5\%. It is refused below 50 observations
and warns below 100.

\emph{Interpretation.} A rejection says that the null hypothesis fails. \code{leading} and the
component p-values describe the sample and are not adjusted for looking at three statistics;
the adjusted statements are the joint p-value and the single-series p-values. The maximum over
series depends on the coordinates in which the series are recorded; the system statistic does
not.

\emph{Serially dependent differences.} Sign-flipped paths have no serial dependence, so with
serially dependent differences question 1 is not covered by the argument. In the simulations of
the guide the default kept its size with first-order autoregressive differences and rejected
27\% of random-walk systems with moving-average differences of coefficient \eqn{-0.5}. A null
model with four lagged differences (\code{null_lags = 4}) brought this to 2\%, and four lagged
differences in the statistics (\code{k = 5, p = 4, lags = 4}) to 4\%; with coefficient
\eqn{-0.8} only \code{null_lags = 8} held the level. The repairs cost power, and a long null
model leaves none against a stationary combination (2\% to 4\% against a combination with root
0.80, where the default has 21\%).

The idea of joining the scalar and the vector statistics in one test is due to Edward Herranz
(2026).
}
\value{
An object of class \code{"lagrank_joint"} with components \code{p.value} (\code{NA} when the test
is inconclusive), \code{reject}, \code{level}, \code{statistics}
(\code{vector}, \code{upper}, \code{lower}), \code{component.p.values}, \code{leading},
\code{roots} (the signed root of each series), \code{series.upper}, \code{series.lower},
\code{series} (data frame: \code{series}, \code{root}, \code{p.lower}, \code{p.upper}),
\code{flagged} (data frame: \code{series}, \code{tail}, \code{p.value}), \code{series.method}, \code{method}
(\code{"sign flips"} or \code{"restricted wild bootstrap"}), \code{null.root} (largest modulus
among the roots of the fitted null model that are not unit roots; 0 with sign flips),
\code{note} and the settings (\code{rank}, \code{null.lags}, \code{weights}, \code{vector},
\code{k}, \code{p}, \code{lags}, \code{nsim}).
}
\references{
Cavaliere, G., Rahbek, A. and Taylor, A. M. R. (2012) Bootstrap determination of the
co-integration rank in vector autoregressive models. \emph{Econometrica} \bold{80}, 1721--1740.
\doi{10.3982/ECTA9099}

Cavaliere, G., Rahbek, A. and Taylor, A. M. R. (2014) Bootstrap determination of the
co-integration rank in heteroskedastic VAR models. \emph{Econometric Reviews} \bold{33},
606--650. \doi{10.1080/07474938.2013.825175}

Westfall, P. H. and Young, S. S. (1993) \emph{Resampling-Based Multiple Testing}. Wiley.
}
\seealso{\code{\link{stacked_rank_test}}, \code{\link{signed_root}}}
\examples{
set.seed(7)
Y <- apply(matrix(rnorm(4 * 205), 205, 4), 2, cumsum)       # four random walks
joint_unit_root_test(Y, nsim = 99, seed = 1)

Z <- Y                                                      # first series: root 1.03
e <- diff(Y[, 1])
for (t in 2:205) Z[t, 1] <- 1.03 * Z[t - 1, 1] + e[t - 1]
joint_unit_root_test(Z, nsim = 99, seed = 1)
joint_unit_root_test(Z, nsim = 99, seed = 1, weights = c(vector = 0, lower = 0))$series
joint_unit_root_test(Z, nsim = 99, seed = 1, series_pvalue = "table")$flagged

W <- Y                                                      # series 2 = series 1 + stationary noise
u <- as.numeric(stats::filter(rnorm(205), 0.5, "recursive"))
W[, 2] <- Y[, 1] + u
joint_unit_root_test(W, nsim = 99, seed = 1)               # rank 0 is rejected
joint_unit_root_test(W, nsim = 99, seed = 1, rank = 1)     # one stationary combination
}
\keyword{ts}
\keyword{multivariate}
\keyword{htest}
