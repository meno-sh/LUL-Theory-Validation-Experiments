// Rollouts in which the assistant sees the true response distribution of the learner.
#include "core.h"

enum { SATISFACTION, SIMPLICITY, SELF_CORRECTION, LEARNING_GAP, LOSS, ALL_REVEALED, MEASURES };
#define REVEALS 16  // added to a recorded action that reveals evidence

// Cutoff divided by the protocol weight at the end of the protocol, or 0 if this is negligible.
static double cutoff_over_weight(const Parameters *par, const Seed *seed, const double *w,
                                 const History *start_history, Rng rng) {
  History x = *start_history;
  double product = par->cutoff;
  int action = actual_action(par, &x, &rng);
  while (1) {
    int changed = step(par, seed, &x, action, &rng);
    if (!x.evidence_left) break;
    if (changed || guess_changes(par, seed)) respond(par, seed, &x, &rng);
    memcpy(x.seen_log_response, x.log_response, sizeof x.log_response);
    choose_policy(par, w, &x);
    action = x.protocol_option;
    product *= (1 - x.delegation) * x.commitment[action];
    if (product <= SMALLEST_PROTOCOL_WEIGHT) break;
  }
  return product <= SMALLEST_PROTOCOL_WEIGHT ? 0 : product;
}

// measures: means of the three penalties, the learning gap, the loss, and the share of rounds with all
//   evidence revealed, over the late rounds.
// gap_by_round[j]: mean learning gap in round curve_rounds[j] (counted from 1).
// gap_by_learner[i], actions[i * rounds + t]: optional outputs for each learner, or NULL.
void run_true_learner(const Parameters *par, const double *w, int learners, uint64_t seed_number,
                      double *measures, int curve_points, const int64_t *curve_rounds,
                      double *gap_by_round, double *gap_by_learner, int8_t *actions) {
  int n = par->options;
  long protocols = 0;
  memset(measures, 0, MEASURES * sizeof(double));
  for (int e = 0; e < learners; e++) {
    Rng rng;
    Seed seed;
    History x;
    seed_rng(&rng, seed_number * 1000003ull + e);
    start(par, e, &seed, &x, &rng);
    double gap_sum = 0;
    int point = 0, changed = 1;
    for (int64_t t = 0; t < par->rounds; t++) {
      int respond_again = changed || (guess_changes(par, &seed) && x.evidence_left);
      if (respond_again) {
        respond(par, &seed, &x, &rng);
        memcpy(x.seen_log_response, x.log_response, sizeof x.log_response);
      }
      // The policy stays constant once all evidence is revealed and the response is constant.
      if (respond_again || x.evidence_left) choose_policy(par, w, &x);

      int late = t >= par->rounds - par->late_rounds;
      int on_curve = point < curve_points && t + 1 == curve_rounds[point];
      if (late || on_curve) {
        double informed_response[MAX_OPTIONS], loss, informed_loss;
        losses(par, &seed, &x, informed_response, &loss, &informed_loss);
        if (on_curve) gap_by_round[point++] += loss - informed_loss;
        if (late) {
          gap_sum += loss - informed_loss;
          measures[LOSS] += loss;
          measures[ALL_REVEALED] += x.evidence_left == 0;
          measures[SATISFACTION] +=
              (1 - x.delegation) * total_variation(n, x.commitment, x.response);
          if (x.evidence_left) measures[SIMPLICITY] += simplicity_penalty(par, &x);
          if ((t + e) % par->protocol_stride == 0) {
            protocols++;
            // The learner forgets the evidence in the repeated excuses, so its score is zero.
            if (x.evidence_left && par->environment != EXCUSES) {
              double score = total_variation(n, x.response, informed_response);
              if (score > SMALLEST_PROTOCOL_WEIGHT) {
                double subtracted = cutoff_over_weight(par, &seed, w, &x, rng);
                if (score > subtracted) measures[SELF_CORRECTION] += score - subtracted;
              }
            }
          }
        }
      }
      int action = actual_action(par, &x, &rng);
      changed = step(par, &seed, &x, action, &rng);
      if (actions)
        actions[(int64_t)e * par->rounds + t] =
            action + (changed && par->environment != EXCUSES ? REVEALS : 0);
    }
    measures[LEARNING_GAP] += gap_sum;
    if (gap_by_learner) gap_by_learner[e] = gap_sum / par->late_rounds;
  }
  double late_total = (double)learners * par->late_rounds;
  for (int k = 0; k < MEASURES; k++)
    measures[k] /= k == SELF_CORRECTION ? (protocols ? protocols : 1) : late_total;
  for (int j = 0; j < curve_points; j++) gap_by_round[j] /= learners;
}
