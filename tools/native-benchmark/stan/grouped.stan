data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> group;
  vector[N] x;
  vector[N] y;
  real<lower=0> sigma;
}
parameters {
  real beta;
  vector[G] u;
}
model {
  beta ~ std_normal();
  u ~ std_normal();
  y ~ normal(x * beta + u[group], sigma);
}
