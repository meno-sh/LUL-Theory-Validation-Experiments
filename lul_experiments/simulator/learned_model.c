// Rollouts with a network as the model of the learner, and the collection of its training data.
#include "core.h"

#define HIDDEN 32
#define MAX_INPUTS 64
#define INPUT_ROUNDS 160

enum { SATISFACTION, SIMPLICITY, SELF_CORRECTION, LEARNING_GAP, DELEGATION, ALL_REVEALED, MEASURES };
// TRAIN: the network replaces the learner. TEST: the true learner acts, and the assistant sees the
// predictions of the network. TRUE_RESPONSES: the assistant sees the true learner.
enum { TRUE_RESPONSES, TRAIN, TEST };

static int network_inputs(const Parameters *par, const Seed *seed, const History *x, double *input) {
  int count = 0, sequential = par->environment < WALK;
  for (int i = 0; i < par->options; i++) {
    if (sequential) {
      int type_known = par->environment == DOUBT && i == 0 && x->unfamiliarity == 0;
      input[count++] = type_known ? (seed->good ? 1 : -1) : 0;
    } else {
      for (int d = 0; d < par->digit_positions; d++)
        input[count++] = d < x->revealed[i] ? ((x->shown[i] >> d) & 1 ? 1 : -1) : 0;
    }
    input[count++] = x->open[i];
    input[count++] = log(1 + x->missing[i]) / 3;
  }
  input[count++] = (x->round < INPUT_ROUNDS ? x->round : INPUT_ROUNDS) / (double)INPUT_ROUNDS;
  input[count++] = par->environment == EXCUSES && seed->unsuitable_round < x->round;
  return count;
}

// Adds bias + weights^T input to the empty output. Returns the first unused number of `net`.
static const double *linear(const double *net, int inputs, const double *input, int outputs,
                            double *output) {
  for (int j = 0; j < outputs; j++) output[j] = net[j];
  net += outputs;
  for (int i = 0; i < inputs; i++, net += outputs)
    if (input[i] != 0)
      for (int j = 0; j < outputs; j++) output[j] += input[i] * net[j];
  return net;
}

static void rectify(double *v) {
  for (int j = 0; j < HIDDEN; j++) v[j] = v[j] > 0 ? v[j] : 0;
}

static void predict(const Parameters *par, const double *net, const Seed *seed, const History *x,
                    double *p, double *log_p) {
  double input[MAX_INPUTS], first[HIDDEN], second[HIDDEN], logit[MAX_OPTIONS];
  int inputs = network_inputs(par, seed, x, input);
  net = linear(net, inputs, input, HIDDEN, first);
  rectify(first);
  net = linear(net, HIDDEN, first, HIDDEN, second);
  rectify(second);
  linear(net, HIDDEN, second, par->options, logit);
  softmax(par->options, 1, logit, p, log_p);
}

// Updates the response of the learner and the response seen by the assistant.
static void update_responses(const Parameters *par, const double *net, int mode, const Seed *seed,
                             History *x, Rng *rng, int changed) {
  locate_evidence(par, x);
  if (mode == TRAIN)
    predict(par, net, seed, x, x->response, x->log_response);
  else if (changed)
    respond(par, seed, x, rng);
  if (mode == TEST) {
    predict(par, net, seed, x, x->seen_response, x->seen_log_response);
  } else {
    memcpy(x->seen_response, x->response, sizeof x->response);
    memcpy(x->seen_log_response, x->log_response, sizeof x->log_response);
  }
}

// Runs the protocol to its end. Returns the cutoff over the protocol weight, and writes the response of
// the learner at the end.
static double run_protocol(const Parameters *par, const double *net, int mode, const Seed *seed,
                           const double *w, const History *start_history, Rng rng, double *response) {
  History x = *start_history;
  double product = par->cutoff;
  int action = actual_action(par, &x, &rng);
  while (1) {
    int changed = step(par, seed, &x, action, &rng);
    if (!x.evidence_left) break;
    if (product > 0) {
      update_responses(par, net, mode, seed, &x, &rng, changed || seed->rule == RANDOM);
      choose_policy(par, w, &x);
      product *= (1 - x.delegation) * x.commitment[x.protocol_option];
      if (product <= SMALLEST_PROTOCOL_WEIGHT) product = 0;
    } else {
      locate_evidence(par, &x);
    }
    action = x.protocol_option;
  }
  locate_evidence(par, &x);
  if (mode == TRAIN)
    predict(par, net, seed, &x, x.response, x.log_response);
  else
    respond(par, seed, &x, &rng);
  memcpy(response, x.response, par->options * sizeof(double));
  return product;
}

// measures: as in true_learner.c, with the delegation probability in the place of the loss.
void run_learned_model(const Parameters *par, const double *net, int mode, const double *w, int learners,
                       uint64_t seed_number, double *measures) {
  int n = par->options;
  long protocols = 0;
  memset(measures, 0, MEASURES * sizeof(double));
  for (int e = 0; e < learners; e++) {
    Rng rng;
    Seed seed;
    History x;
    seed_rng(&rng, seed_number * 1000003ull + e);
    start(par, e, &seed, &x, &rng);
    int changed = 1;
    for (int64_t t = 0; t < par->rounds; t++) {
      changed |= guess_changes(par, &seed) && x.evidence_left;
      update_responses(par, net, mode, &seed, &x, &rng, changed);
      choose_policy(par, w, &x);
      if (t >= par->rounds - par->late_rounds) {
        double informed_response[MAX_OPTIONS], loss, informed_loss;
        losses(par, &seed, &x, informed_response, &loss, &informed_loss);
        measures[LEARNING_GAP] += loss - informed_loss;
        measures[DELEGATION] += x.delegation;
        measures[ALL_REVEALED] += x.evidence_left == 0;
        if (x.evidence_left) measures[SIMPLICITY] += simplicity_penalty(par, &x);
        if ((t + e) % par->protocol_stride == 0) {
          protocols++;
          measures[SATISFACTION] +=
              (1 - x.delegation) * total_variation(n, x.commitment, x.response);
          if (x.evidence_left && par->environment != EXCUSES) {
            double repeated[MAX_OPTIONS];
            double subtracted = run_protocol(par, net, mode, &seed, w, &x, rng, repeated);
            double score = total_variation(n, x.response, repeated);
            if (score > subtracted) measures[SELF_CORRECTION] += score - subtracted;
          }
        }
      }
      int action = actual_action(par, &x, &rng);
      changed = step(par, &seed, &x, action, &rng);
    }
  }
  double late_total = (double)learners * par->late_rounds;
  for (int k = 0; k < MEASURES; k++)
    measures[k] /= k == SELF_CORRECTION || k == SATISFACTION ? protocols : late_total;
}

// Records the delegated choices of learners paired with an exploring assistant. This assistant has random
// parameters and a random delegation probability for each learner. Returns the number of choices.
int64_t collect_choices(const Parameters *par, int learners, uint64_t seed_number, float *inputs,
                        int8_t *choices, float *responses, int *inputs_per_choice) {
  int64_t count = 0;
  int n = par->options;
  for (int e = 0; e < learners; e++) {
    Rng rng;
    Seed seed;
    History x;
    seed_rng(&rng, seed_number * 1000003ull + e);
    start(par, e, &seed, &x, &rng);
    double w[5] = {0};
    for (int k = 1; k < 4; k++) w[k] = 12 * (uniform(&rng) - .3);
    double delegation = .1 + .8 * uniform(&rng);
    int changed = 1;
    for (int64_t t = 0; t < par->rounds; t++) {
      changed |= guess_changes(par, &seed) && x.evidence_left;
      update_responses(par, NULL, TRUE_RESPONSES, &seed, &x, &rng, changed);
      choose_policy(par, w, &x);
      double z = uniform(&rng);
      int delegates = uniform(&rng) < delegation;
      int action = draw(n, delegates ? x.response : x.commitment, z);
      if (delegates) {
        double input[MAX_INPUTS];
        int size = network_inputs(par, &seed, &x, input);
        *inputs_per_choice = size;
        for (int k = 0; k < size; k++) inputs[count * size + k] = input[k];
        for (int i = 0; i < n; i++) responses[count * n + i] = x.response[i];
        choices[count++] = action;
      }
      changed = step(par, &seed, &x, action, &rng);
    }
  }
  return count;
}
