\name{format_pvalue}
\alias{format_pvalue}
\title{Write a p-value, showing censoring}
\description{
Tabulated p-values of this package are censored to \eqn{[0.001, 0.999]}. \code{format_pvalue}
writes a p-value so that a value at either boundary is shown as a bound.
}
\usage{
format_pvalue(p, tabulated = TRUE)
}
\arguments{
\item{p}{a p-value.}
\item{tabulated}{whether the p-value was read from a table and is therefore censored. Simulated p-values are not censored.}
}
\value{
A character string: \code{"<= 0.001"} or \code{">= 0.999"} at the boundaries of a tabulated
p-value, otherwise the value to four significant digits.
}
\seealso{\code{\link{pvalue_from_table}}}
\examples{
format_pvalue(pvalue_from_table(60))
format_pvalue(0.0314)
format_pvalue(0.001, tabulated = FALSE)
}
\keyword{print}
