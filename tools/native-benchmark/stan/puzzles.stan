// Deterministic reference restricted to one observation per participant
// and 2 x 2 cell. Each column of Z is an orthonormal within-subject contrast.
// The mixing variables are half-normal x with g = r^2 / x^2.
functions {
  vector mix(vector t, vector x, vector w, real deviations, real common,
             int df, real random_scale, real fixed_scale, int intercept) {
    int nr = random_scale > 0 ? rows(x) : 1;
    int nf = fixed_scale > 0 ? rows(x) : 1;
    vector[rows(t)] result = rep_vector(0, rows(t));
    for (i in 1:nr) {
      real u = 1 + random_scale / square(x[i]);
      real mass = (nr == 1 ? 1 : w[i]) * pow(u, -0.5 * df);
      for (j in 1:nf) {
        real total = intercept ? 1 : u + fixed_scale / square(x[j]);
        result += mass * (nf == 1 ? 1 : w[j]) / sqrt(total)
                  * exp(-t * (deviations / u + common / total));
      }
    }
    return result;
  }
}
data {
  int<lower=2> J;
  matrix[J, 4] y;
  matrix[4, 4] H;
  int<lower=2> L;
  vector<lower=0>[L] x;
  vector<lower=0>[L] w;
  int<lower=2> T;
  vector[T] log_t;
  vector<lower=0>[T] dt;
}
generated quantities {
  vector[10] log_bf;
  {
    matrix[J, 4] z = (y - mean(to_vector(y))) * H;
    real ss = dot_self(to_vector(z));
    real nu = (4 * J - 1) * 0.5;
    vector[T] t = exp(log_t);
    vector[T] weights = dt .* exp(nu * log_t - lgamma(nu));
    vector[4] a;
    vector[4] b;
    for (i in 1:4) {
      a[i] = J * square(mean(z[, i])) / ss;
      b[i] = dot_self(z[, i] - mean(z[, i])) / ss;
    }
    weights = weights .* mix(t, x, w, b[1], a[1], J-1, 4, 0, 1);
    for (slopes in 0:1) {
      array[2, 3] vector[T] f;
      for (k in 2:4) {
        for (fixed in 0:1) {
          f[fixed+1, k-1] = mix(t, x, w, b[k], a[k], J-1,
              k == 4 ? 0 : 2 * slopes, (k == 4 ? J : 2 * J) * 0.25 * fixed, 0);
        }
      }
      for (m in 1:5) {
        int shape = m == 2 || m >= 4;
        int color = m >= 3;
        log_bf[5 * slopes + m] = log(sum(weights .* f[1+shape,1]
            .* f[1+color,2] .* f[1+(m == 5),3]));
      }
    }
  }
}
