# Pass the compiled anova example and optionally --replicate.
# BayesFactor supplies the data and the design, including its own contrast basis.
suppressPackageStartupMessages(library(BayesFactor))
stopifnot(packageVersion("BayesFactor") == "0.9.12-4.8")
data(puzzles)
set.seed(20261221)
options(BFprogress = FALSE)
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L || (length(args) == 2L && args[2] == "--replicate"))
input <- with(puzzles, paste(RT, as.integer(ID), as.integer(shape), as.integer(color)))
run <- function(seed) {
  output <- system2(normalizePath(args[1]), args = as.character(seed), input = input, stdout = TRUE)
  stopifnot(is.null(attr(output, "status")), length(output) == 6L)
  fit <- read.table(text = output, col.names = c("structure", "at", "logBF", "se", "ess", "maxWeight"))
  stopifnot(identical(as.character(fit$structure), rep(c("intercept", "slopes"), each = 3L)))
  fit
}
fit <- run(20261221)
forms <- list(RT ~ color + ID, RT ~ shape + color + ID, RT ~ shape * color + ID,
              RT ~ color + ID + shape:ID + color:ID,
              RT ~ shape + color + ID + shape:ID + color:ID,
              RT ~ shape * color + ID + shape:ID + color:ID)
g <- c(shape = 0.4, color = 0.2, ID = 1.3, "shape:color" = 0.8,
       "shape:ID" = 1.7, "color:ID" = 0.15)
types <- c(shape = "fixed", color = "fixed", ID = "random")
canonical <- function(labels) {
  vapply(strsplit(labels, ":", fixed = TRUE), function(parts)
    paste(sort(parts), collapse = ":"), character(1))
}
names(g) <- canonical(names(g))

# Independent observation-space calculation with a flat intercept.
conditional <- function(form) {
  X <- as.matrix(BayesFactor:::fullDesignMatrix(form, puzzles, types))
  terms <- canonical(names(BayesFactor:::createGMap(form, puzzles, types)))
  stopifnot(all(terms %in% names(g)))
  A <- sweep(X, 2, sqrt(g[terms]), "*")
  n <- nrow(X)
  L <- t(chol(diag(n) + tcrossprod(A)))
  y <- puzzles$RT
  u <- forwardsolve(L, rep(1, n))
  z <- forwardsolve(L, y)
  e <- z - u * sum(u * z) / sum(u^2)
  -sum(log(diag(L))) - 0.5 * log(sum(u^2) / n) -
    0.5 * (n - 1) * log(sum(e^2) / sum((y - mean(y))^2))
}
fit$reference_at <- vapply(forms, conditional, numeric(1))
stopifnot(max(abs(fit$at - fit$reference_at)) < 1e-10)
reference <- lapply(forms, function(form) {
  model <- lmBF(form, data = puzzles, whichRandom = "ID", method = "importance",
                iterations = 100000, progress = FALSE)
  extractBF(model, logbf = TRUE)
})
fit$reference <- vapply(reference, function(x) x$bf, numeric(1))
fit$reference_se <- vapply(reference, function(x) x$error, numeric(1))

# A second oracle specific to this complete balanced 2 x 2 design.
# In orthonormal cell coordinates each contrast has a common direction
# and J-1 participant deviations. Integrating a scalar precision last
# leaves independent one- or two-dimensional scale integrals per contrast.
balanced <- function(order) {
  stopifnot(all(xtabs(~ ID + shape + color, puzzles) == 1))
  y <- with(puzzles, RT - mean(RT))
  a <- 2 * as.integer(puzzles$shape) - 3
  b <- 2 * as.integer(puzzles$color) - 3
  z <- rowsum(cbind(1, a, b, a*b) * y / 2, puzzles$ID)
  J <- nrow(z)
  common <- J * colMeans(z)^2 / sum(y^2)
  deviation <- colSums(scale(z, scale = FALSE)^2) / sum(y^2)
  nu <- (length(y) - 1) / 2

  # Gauss-Legendre on the half-normal variable over [0,10].
  j <- seq_len(order - 1L)
  tri <- matrix(0, order, order)
  tri[cbind(j,j+1)] <- j / sqrt(4*j^2-1)
  rule <- eigen(tri + t(tri), symmetric = TRUE)
  x <- 5 * (1 + rule$values)
  weights <- 20 * rule$vectors[1,]^2 * dnorm(x)
  mix <- function(i, fixed, random) {
    u <- if (random) 1 + (if (i == 1) 4 else 2) / x^2 else 1
    v <- if (fixed) (if (i == 4) J else 2*J) * 0.25 / x^2 else 0
    weight <- outer(if (random) weights else 1, if (fixed) weights else 1)
    total <- outer(u, v, "+")
    if (i == 1) total[] <- 1  # flat intercept removes this direction
    w <- weight * u^(-(J-1)/2) / sqrt(total)
    s <- deviation[i]/u + common[i]/total
    function(t) sum(w * exp(-t * s))
  }
  vapply(1:6, function(m) {
    components <- list(mix(1,FALSE,TRUE), mix(2,m%%3!=1,m>3),
                       mix(3,TRUE,m>3), mix(4,m%%3==0,FALSE))
    integrand <- function(log_t) {
      parts <- vapply(components, function(f) f(exp(log_t)), numeric(1))
      exp(nu * log_t - lgamma(nu)) * prod(parts)
    }
    log(integrate(Vectorize(integrand), -4, 12, rel.tol=1e-10)$value)
  }, numeric(1))
}
reference64 <- balanced(64)
reference96 <- balanced(96)
fit$quadrature <- reference96
print(fit, digits = 10)
cat("Max conditional difference", max(abs(fit$at - fit$reference_at)), "\n")
cat("Max quadrature change", max(abs(reference64 - reference96)), "\n")
# The original cell means have exactly zero interaction. Integrating
# (1 + 3/z^2)^(-1/2) for half-normal z gives this ratio analytically.
exact <- log(2) + 1.5 + pnorm(-sqrt(3), log.p = TRUE)
stopifnot(max(abs(reference64 - reference96)) < 1e-8,
          max(abs(diff(reference96)[c(2, 5)] - exact)) < 1e-10)
# The package's relative error approximates the log-scale SE to first order.
variance <- fit$se^2 + fit$reference_se^2
stopifnot(all(fit$ess > 1000), all(fit$maxWeight < 0.01),
          all(abs(fit$logBF - fit$reference) < 6 * sqrt(variance)),
          all(abs(fit$logBF - fit$quadrature) < 5 * fit$se))
for (i in c(1, 2, 4, 5)) {
  pair <- i:(i + 1)
  a <- diff(fit$logBF[pair])
  b <- diff(fit$reference[pair])
  d <- diff(fit$quadrature[pair])
  term <- if (i %% 3 == 1) "shape" else "interaction"
  cat(fit$structure[i], term, "log BF", a, "reference", b, "quadrature", d, "\n")
  stopifnot(abs(a - b) < 6 * sqrt(sum(variance[pair])),
            abs(a - d) < 5 * sqrt(sum(fit$se[pair]^2)))
}

if (length(args) == 2L) {
  deviations <- vapply(101:112, function(i) {
    trial <- run(2*i)
    stopifnot(all(trial$ess > 1000), all(trial$maxWeight < 0.01))
    (trial$logBF - reference96) / trial$se
  }, numeric(6))
  print(cbind(mean = rowMeans(deviations), sd = apply(deviations, 1, sd),
              maxAbs = apply(abs(deviations), 1, max)))
  stopifnot(max(abs(deviations)) < 5)
}
