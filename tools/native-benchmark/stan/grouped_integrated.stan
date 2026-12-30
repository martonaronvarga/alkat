data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> group;
  vector[N] x;
  vector[N] y;
  real<lower=0> sigma;
}
transformed data {
  // For each group the covariance has eigenvalue sigma^2 + n on
  // its constant direction and sigma^2 on its n - 1 contrasts.
  real xx;
  real xy;
  real yy;
  real log_norm;
  {
    vector[G] n = rep_vector(0, G);
    vector[G] mx = rep_vector(0, G);
    vector[G] my = rep_vector(0, G);
    real v = square(sigma);
    for (i in 1:N) {
      n[group[i]] += 1;
      mx[group[i]] += x[i];
      my[group[i]] += y[i];
    }
    if (min(n) == 0) reject("empty group");
    mx ./= n;
    my ./= n;
    xx = dot_self(x - mx[group]) / v + dot_product(n ./ (v + n), square(mx));
    xy = dot_product(x - mx[group], y - my[group]) / v
         + dot_product(n ./ (v + n), mx .* my);
    yy = dot_self(y - my[group]) / v + dot_product(n ./ (v + n), square(my));
    log_norm = -0.5 * (N * log(2 * pi() * v) + sum(log1p(n / v)));
  }
}
parameters {
  real beta;
}
model {
  beta ~ std_normal();
  target += log_norm - 0.5 * (yy - 2 * beta * xy + square(beta) * xx);
}
