// Compile with -include <stanc output>. Keep four native Stan NUTS chains
// alive across precision checks, including each adapted metric and RNG.
#include <stan/io/json/json_data.hpp>
#include <stan/mcmc/hmc/nuts/adapt_diag_e_nuts.hpp>
#include <stan/model/log_prob_grad.hpp>
#include <stan/services/util/create_rng.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

using Clock = std::chrono::steady_clock;
constexpr int warmup = 512;
constexpr int depth = 8;
constexpr int chains = 4;
static_assert(sizeof(double) == 8);

struct Chain {
  stan::rng_t rng;
  stan::mcmc::adapt_diag_e_nuts<stan_model, stan::rng_t> nuts;
  stan::mcmc::sample state;
  stan::callbacks::logger logger;
  std::vector<double> stats;

  Chain(stan_model& model, unsigned seed, int c)
      : rng(stan::services::util::create_rng(seed, c + 1)),
        nuts(model, rng),
        state(Eigen::VectorXd::Constant(model.num_params_r(), 0.1 * (c - 1.5)), 0, 0) {
    // Match Stan's hmc_nuts_diag_e_adapt and run_adaptive_sampler services,
    // including the native initial step search.
    nuts.set_nominal_stepsize(0.1);
    nuts.set_stepsize_jitter(0);
    nuts.set_max_depth(depth);
    auto& adapt = nuts.get_stepsize_adaptation();
    adapt.set_mu(0);
    adapt.set_delta(0.8);
    adapt.set_gamma(0.05);
    adapt.set_kappa(0.75);
    adapt.set_t0(10);
    nuts.set_window_params(warmup, 75, 50, 25, logger);
    nuts.engage_adaptation();
    state.cont_params(nuts.z().q);
    nuts.init_stepsize(logger);
  }

  void step() {
    state = nuts.transition(state, logger);
    stats.clear();
    nuts.get_sampler_params(stats);  // step size, depth, leapfrogs, divergent, energy
    if (stats.size() != 5) throw std::runtime_error("unexpected Stan diagnostics");
  }
};

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("expected seed in the fit directory");
  const unsigned seed = std::stoul(argv[1]);
  std::ifstream input("data.json");
  stan::json::json_data data(input);
  stan_model model(data, seed, &std::cerr);
  std::cout << std::setprecision(17) << "{\"probes\":[";
  for (double base : {-0.25, 0.5}) {
    std::vector<double> q(model.num_params_r()), grad;
    for (size_t j = 0; j < q.size(); ++j) q[j] = base + j / 32.0;
    std::vector<int> ints;
    const auto lp = stan::model::log_prob_grad<false, true>(model, q, ints, grad);
    std::cout << (base < 0 ? "[" : ",[") << lp;
    for (double g : grad) std::cout << "," << g;
    std::cout << "]";
  }
  std::vector<std::unique_ptr<Chain>> bank;
  int steps = 0, divergences = 0, saturations = 0;
  auto start = Clock::now();
  for (int c = 0; c < chains; ++c) {
    bank.emplace_back(std::make_unique<Chain>(model, seed, c));
    auto& chain = *bank.back();
    for (int i = 0; i < warmup; ++i) {
      chain.step();
      steps += static_cast<int>(chain.stats[2]);
      divergences += chain.stats[3] != 0;
      saturations += chain.stats[1] >= depth;
    }
    chain.nuts.disengage_adaptation();
  }
  const std::chrono::duration<double> elapsed = Clock::now() - start;
  std::cout << "],\"warmup\":" << chains * warmup << ",\"warmup_s\":" << elapsed.count()
            << ",\"warmup_steps\":" << steps << ",\"warmup_divergences\":" << divergences
            << ",\"warmup_saturations\":" << saturations << ",\"jit_s\":0}" << std::endl;
  int previous = 0, end;
  while (std::cin >> end) {
    if (end <= previous || end > 8192) throw std::runtime_error("bad checkpoint");
    std::ofstream out("segment-" + std::to_string(end) + ".bin", std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<double> row(model.num_params_r() + 3);
    std::cout << "{\"step_sizes\":[";
    for (auto& chain : bank) {
      for (int i = previous; i < end; ++i) {
        chain->step();
        int j = 0;
        for (; j < chain->state.size_cont(); ++j) row[j] = chain->state.cont_params(j);
        row[j] = chain->stats[2];
        row[j + 1] = chain->stats[3];
        row[j + 2] = chain->stats[1] >= depth;
        out.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(double));
      }
      std::cout << (&chain == &bank.front() ? "" : ",") << chain->stats[0];
    }
    out.close();
    previous = end;
    std::cout << "]}" << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
