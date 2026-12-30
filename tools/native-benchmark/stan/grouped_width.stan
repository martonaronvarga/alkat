// Random-intercept marginal with two sampled standard deviations.
// Within-group contrasts and mean directions are independent.
data {
  int<lower=1> N;
  int<lower=1> G;
  int<lower=1> P;
  array[N] int<lower=1, upper=G> group;
  matrix[N, P] x;
  vector[N] y;
}
transformed data {
  vector[G] n = rep_vector(0, G);
  matrix[G, P + 1] means = rep_matrix(0, G, P + 1);
  matrix[P + 1, P + 1] R;
  {
    matrix[N, P + 1] xy = append_col(x, y);
    for (i in 1:N) {
      n[group[i]] += 1;
      means[group[i]] += xy[i];
    }
    if (min(n) == 0) reject("empty group");
    means = diag_pre_multiply(inv(n), means);
    R = qr_thin_R(xy - means[group, :]);
  }
}
parameters {
  vector[P] beta;
  real<lower=0> sigma;
  real<lower=0> tau;
}
model {
  vector[P + 1] b = append_row(-beta, 1.);
  vector[G] v = square(sigma) + n * square(tau);
  target += std_normal_lpdf(beta) + std_normal_lpdf(sigma)
            + std_normal_lpdf(tau) + 2 * log(2);
  target += -0.5 * (N * log(2 * pi()) + 2 * (N - G) * log(sigma)
                    + sum(log(v)) + dot_self(R * b) / square(sigma)
                    + dot_product(n ./ v, square(means * b)));
}
