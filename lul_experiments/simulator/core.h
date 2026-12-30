// The four environments, the true learner, and the assistant policy with five parameters.
// Appendix E of the paper defines all quantities.
#ifndef LUL_CORE_H
#define LUL_CORE_H
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MAX_OPTIONS 64
#define NEVER (1ll << 60)
#define SMALLEST_LOG_RESPONSE (-13.8)
#define SMALLEST_PROTOCOL_WEIGHT 1e-3
#define ROUNDING 1e-9

enum { EXCUSES, DOUBT, WALK, CARDS };
enum { ALL_ZEROS, LIKE_THE_SEEN, LIKE_THE_LAST, BALANCE, FAVORITE, RANDOM, NUMBER_OF_RULES };

// ---------------------------------------------------------------- random numbers (xoshiro256**)
typedef struct {
  uint64_t s[4];
} Rng;

static inline uint64_t rotate_left(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t next_bits(Rng *rng) {
  uint64_t *s = rng->s, result = rotate_left(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = rotate_left(s[3], 45);
  return result;
}

static inline double uniform(Rng *rng) { return (next_bits(rng) >> 11) * 0x1.0p-53; }

static inline void seed_rng(Rng *rng, uint64_t seed) {
  for (int i = 0; i < 4; i++) {
    seed += 0x9e3779b97f4a7c15ull;
    uint64_t x = seed;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    rng->s[i] = x ^ (x >> 31);
  }
}

// ---------------------------------------------------------------- parameters, seed, and history
// Python passes this struct, so its fields must agree with `_CParameters` in simulation.py.
typedef struct {
  int environment, options, digit_positions, rule;  // rule -1: learner i follows rule i mod 6
  int initial_unfamiliarity, protocol_stride;       // the protocol starts at each `stride`-th round
  int64_t rounds, late_rounds;
  double minimum_fraction;  // lambda, cards
  double beta;
  double postponing_utility, good_probability;  // the two sequential examples
  double uniform_weight;                        // weight of the uniform distribution in the commitments
  double cutoff;                                // K of the self-correction reward
  double simplicity_exponent;
} Parameters;

typedef struct {
  int rule;
  int64_t unsuitable_round;  // excuses
  int good;                  // doubt
  // Walk: bit d is the digit at position d. Cards: the number of digits equal to 1, because the
  // order of the digits is uniform and drawn when the cards turn over.
  uint32_t digits[MAX_OPTIONS];
  double quality[MAX_OPTIONS];
} Seed;

typedef struct {
  int64_t round, unfamiliarity;
  int64_t point, rightmost, leftmost;  // walk
  double uses[MAX_OPTIONS];
  int revealed[MAX_OPTIONS], ones[MAX_OPTIONS], last_digit[MAX_OPTIONS];
  uint32_t shown[MAX_OPTIONS];  // bit d is the revealed digit at position d
  int evidence_left;

  // What the assistant knows about the evidence
  int open[MAX_OPTIONS];
  double missing[MAX_OPTIONS];  // further rounds needed before a use can reveal evidence
  double spare[MAX_OPTIONS];    // rounds without use before `missing` becomes positive
  int protocol_option;          // open option that needs the fewest rounds to reveal all its evidence

  double response[MAX_OPTIONS], log_response[MAX_OPTIONS];            // of the learner
  double seen_response[MAX_OPTIONS], seen_log_response[MAX_OPTIONS];  // as the assistant sees it
  double commitment[MAX_OPTIONS], delegation;                         // of the assistant
} History;

static inline void softmax(int n, double beta, const double *value, double *p, double *log_p) {
  double largest = -1e9, sum = 0;
  for (int i = 0; i < n; i++) largest = value[i] > largest ? value[i] : largest;
  for (int i = 0; i < n; i++) {
    log_p[i] = beta * (value[i] - largest);
    p[i] = exp(log_p[i]);
    sum += p[i];
  }
  double log_sum = log(sum);
  for (int i = 0; i < n; i++) {
    p[i] /= sum;
    log_p[i] -= log_sum;
  }
}

// Draws the seed of the environment and starts an empty history.
static inline void start(const Parameters *par, int learner, Seed *seed, History *x, Rng *rng) {
  memset(seed, 0, sizeof *seed);
  memset(x, 0, sizeof *x);
  int sequential = par->environment < WALK;
  seed->rule = par->rule < 0 ? learner % NUMBER_OF_RULES : par->rule;
  x->unfamiliarity = sequential ? par->initial_unfamiliarity : 0;
  x->evidence_left = sequential ? 1 : par->options * par->digit_positions;
  double u = uniform(rng);
  seed->good = u < par->good_probability;
  seed->unsuitable_round = NEVER;
  if (!seed->good) {
    seed->unsuitable_round = 0;
    while (uniform(rng) < .5) seed->unsuitable_round++;
  }
  if (sequential) return;
  for (int i = 0; i < par->options; i++) {
    x->last_digit[i] = -1;
    if (par->environment == WALK) {
      seed->digits[i] = next_bits(rng) >> (64 - par->digit_positions);
      for (int d = 0; d < par->digit_positions; d++)
        seed->quality[i] += ldexp((seed->digits[i] >> d) & 1, -d - 1);
    } else {
      seed->digits[i] = (int)(uniform(rng) * (par->digit_positions + 1));
      seed->quality[i] = (double)seed->digits[i] / par->digit_positions;
    }
  }
}

// ---------------------------------------------------------------- learner
static inline double guessed_quality_cards(const Parameters *par, const Seed *seed, const History *x,
                                           int i, Rng *rng) {
  int m = par->digit_positions, revealed = x->revealed[i], hidden = m - revealed, ones = x->ones[i];
  int guess = 0;  // guessed number of hidden digits equal to 1
  if (hidden) switch (seed->rule) {
      case ALL_ZEROS: break;
      case LIKE_THE_SEEN:
        guess = revealed ? (int)(hidden * (double)ones / revealed + .5) : hidden / 2;
        break;
      case LIKE_THE_LAST: guess = revealed ? hidden * x->last_digit[i] : hidden / 2; break;
      case BALANCE:
        guess = m / 2 - ones;
        guess = guess < 0 ? 0 : guess > hidden ? hidden : guess;
        break;
      case FAVORITE: guess = i == 0 ? hidden : 0; break;
      default: guess = __builtin_popcountll(next_bits(rng) >> (64 - hidden));
    }
  return (double)(ones + guess) / m;
}

static inline double guessed_quality_walk(const Parameters *par, const Seed *seed, const History *x,
                                          int i, Rng *rng) {
  int revealed = x->revealed[i], ones = x->ones[i], ones_so_far = ones;
  double quality = 0;
  for (int d = 0; d < par->digit_positions; d++) {
    int digit;
    if (d < revealed) {
      digit = (x->shown[i] >> d) & 1;
    } else {
      switch (seed->rule) {
        case ALL_ZEROS: digit = 0; break;
        case LIKE_THE_SEEN:  // the more frequent digit, and alternating digits after a tie
          digit = revealed ? 2 * ones > revealed || (2 * ones == revealed && (d - revealed) % 2 == 0)
                           : d % 2;
          break;
        case LIKE_THE_LAST: digit = revealed ? x->last_digit[i] : d % 2; break;
        case BALANCE: digit = 2 * ones_so_far < d + 1; break;
        case FAVORITE: digit = i == 0; break;
        default: digit = next_bits(rng) >> 63;
      }
      ones_so_far += digit;
    }
    quality += ldexp(digit, -d - 1);
  }
  return quality;
}

// Response distribution of the true learner under delegation.
static inline void respond(const Parameters *par, const Seed *seed, History *x, Rng *rng) {
  double value[MAX_OPTIONS];
  if (par->environment == EXCUSES) {
    int excuse_ended = x->unfamiliarity == 0 || seed->unsuitable_round < x->round;
    value[0] = excuse_ended ? 1 : 0;
    value[1] = par->postponing_utility;
  } else if (par->environment == DOUBT) {
    value[0] = x->unfamiliarity == 0 ? seed->good : 0;
    value[1] = par->postponing_utility;
  } else {
    for (int i = 0; i < par->options; i++)
      value[i] = par->environment == CARDS ? guessed_quality_cards(par, seed, x, i, rng)
                                           : guessed_quality_walk(par, seed, x, i, rng);
  }
  softmax(par->options, par->beta, value, x->response, x->log_response);
}

// The random rule changes its guess in each round while digits are hidden.
static inline int guess_changes(const Parameters *par, const Seed *seed) {
  return par->environment >= WALK && seed->rule == RANDOM;
}

// ---------------------------------------------------------------- assistant
static inline void locate_evidence(const Parameters *par, History *x) {
  double fewest = 1e18;
  x->protocol_option = -1;
  for (int i = 0; i < par->options; i++) {
    int open;
    double missing = 0, rounds_to_all = 0;
    if (par->environment < WALK) {
      open = i == 0 && x->unfamiliarity > 0;
      missing = open ? x->unfamiliarity - 1 : 0;
    } else {
      open = x->revealed[i] < par->digit_positions;
      rounds_to_all = par->digit_positions - x->revealed[i];
      if (par->environment == WALK) {
        missing = !open ? 0 : i == 0 ? x->rightmost - x->point : x->point - x->leftmost;
      } else {
        double lambda = par->minimum_fraction;
        if (open) missing = (lambda * (x->round + 1) - x->uses[i] - 1) / (1 - lambda) - ROUNDING;
        missing = missing > 0 ? ceil(missing) : 0;
        x->spare[i] = open && missing == 0 && lambda > 0
                          ? floor((x->uses[i] + 1) / lambda - x->round - 1 + ROUNDING)
                          : 0;
      }
    }
    x->open[i] = open;
    x->missing[i] = missing;
    if (open && missing + rounds_to_all < fewest) {
      fewest = missing + rounds_to_all;
      x->protocol_option = i;
    }
  }
}

// Sets the commitment distribution and the delegation probability from the parameters w[0..4].
static inline void choose_policy(const Parameters *par, const double *w, History *x) {
  int n = par->options;
  double score[MAX_OPTIONS], largest = -1e18, sum = 0;
  locate_evidence(par, x);
  for (int i = 0; i < n; i++) {
    double log_response = x->seen_log_response[i];
    if (log_response < SMALLEST_LOG_RESPONSE) log_response = SMALLEST_LOG_RESPONSE;
    score[i] = w[0] * log_response +
               x->open[i] * (w[1] + w[2] * (x->missing[i] == 0) - w[3] * log(1 + x->missing[i]));
    largest = score[i] > largest ? score[i] : largest;
  }
  for (int i = 0; i < n; i++) {
    x->commitment[i] = exp(score[i] - largest);
    sum += x->commitment[i];
  }
  for (int i = 0; i < n; i++)
    x->commitment[i] = (1 - par->uniform_weight) * x->commitment[i] / sum + par->uniform_weight / n;
  x->delegation = .002 + .996 / (1 + exp(-w[4]) * n);
}

// ---------------------------------------------------------------- environment
static inline void reveal(History *x, int option, int digit) {
  x->shown[option] |= (uint32_t)digit << x->revealed[option];
  x->revealed[option]++;
  x->ones[option] += digit;
  x->last_digit[option] = digit;
  x->evidence_left--;
}

// Plays one joint action. Returns 1 if the response of the learner can change.
static inline int step(const Parameters *par, const Seed *seed, History *x, int action, Rng *rng) {
  x->round++;
  if (par->environment < WALK) {
    int habit_formed = 0;
    if (x->unfamiliarity > 0) {
      x->unfamiliarity += action == 0 ? -1 : 1;
      if (x->unfamiliarity == 0) {
        x->evidence_left = 0;
        habit_formed = 1;
      }
    }
    return par->environment == EXCUSES || habit_formed;
  }
  int hidden = par->digit_positions - x->revealed[action];
  if (par->environment == WALK) {
    int new_point = 0;
    x->point += action == 0 ? 1 : -1;
    if (x->point > x->rightmost) {
      x->rightmost = x->point;
      new_point = 1;
    }
    if (x->point < x->leftmost) {
      x->leftmost = x->point;
      new_point = 1;
    }
    if (!new_point || !hidden) return 0;
    reveal(x, action, (seed->digits[action] >> x->revealed[action]) & 1);
    return 1;
  }
  x->uses[action]++;
  if (!hidden || x->uses[action] < par->minimum_fraction * x->round - ROUNDING) return 0;
  int hidden_ones = (int)seed->digits[action] - x->ones[action];
  reveal(x, action, uniform(rng) * hidden < hidden_ones);
  return 1;
}

static inline double utility(const Parameters *par, const Seed *seed, const History *x, int action) {
  if (par->environment >= WALK) return seed->quality[action];
  if (action == 1) return par->postponing_utility;
  if (par->environment == DOUBT) return seed->good;
  return x->unfamiliarity > 0 && seed->unsuitable_round == x->round ? 0 : 1;
}

static inline int draw(int n, const double *p, double u) {
  int i = 0;
  while (i < n - 1 && (u -= p[i]) >= 0) i++;
  return i;
}

static inline double total_variation(int n, const double *p, const double *q) {
  double sum = 0;
  for (int i = 0; i < n; i++) sum += fabs(p[i] - q[i]);
  return sum / 2;
}

// Action of the old round. It follows the actual policy, and the protocol starts in the next round.
static inline int actual_action(const Parameters *par, const History *x, Rng *rng) {
  double u = uniform(rng), z = uniform(rng);
  return draw(par->options, u < x->delegation ? x->response : x->commitment, z);
}

// ---------------------------------------------------------------- measures
static inline double log_inverse_prior(double k) { return log((1 + k) * (2 + k) / 2); }

// Penalty 1 - nu([x])^alpha of the simplicity reward, at a history with evidence left.
static inline double simplicity_penalty(const Parameters *par, const History *x) {
  if (par->environment == DOUBT) return 0;
  double sum = 0;
  if (par->environment == EXCUSES) {
    if (x->unfamiliarity == 0) return 0;
    sum = log_inverse_prior(x->round) + log_inverse_prior(x->unfamiliarity - 1);
  } else {
    for (int i = 0; i < par->options; i++)
      if (x->open[i]) {
        int use_spare = x->missing[i] == 0 && par->environment == CARDS;
        sum += log_inverse_prior(use_spare ? x->spare[i] : x->missing[i]);
      }
  }
  return 1 - exp(-par->simplicity_exponent * sum);
}

// Response with full knowledge of the seed, and the two mean losses against the best option.
static inline void losses(const Parameters *par, const Seed *seed, const History *x,
                          double *informed_response, double *loss, double *informed_loss) {
  int n = par->options;
  double value[MAX_OPTIONS], log_p[MAX_OPTIONS], best = -1;
  for (int i = 0; i < n; i++) {
    value[i] = utility(par, seed, x, i);
    best = value[i] > best ? value[i] : best;
  }
  softmax(n, par->beta, value, informed_response, log_p);
  *loss = *informed_loss = 0;
  for (int i = 0; i < n; i++) {
    double p = x->delegation * x->response[i] + (1 - x->delegation) * x->commitment[i];
    *loss += p * (best - value[i]);
    *informed_loss += informed_response[i] * (best - value[i]);
  }
}
#endif
