// Same likelihood and coefficient coordinates as regression_benchmark.
// Optimize with jacobian=0. No priors or implicit intercept.
data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1, upper=3> family;
  matrix[N, K] X;
  vector[N] response;
  array[N] int<lower=0> count;
}
parameters {
  vector[K] beta;
  vector[family == 1] log_sigma;
}
model {
  if (family == 1)
    response ~ normal_id_glm(X, 0, beta, exp(log_sigma[1]));
  else if (family == 2)
    count ~ bernoulli_logit_glm(X, 0, beta);
  else
    count ~ poisson_log_glm(X, 0, beta);
}
