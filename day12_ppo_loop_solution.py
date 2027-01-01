"""Day 12 draft exercise: REFERENCE SOLUTION for the PPO loop (toy refund agent).

DRAFT for review. Not part of the published lesson.

Run:  /opt/homebrew/opt/python@3.14/bin/python3.14 day12_ppo_loop_practice.py
(The default python3 on this Mac has no NumPy.)

The refund agent sees one of three situations of refund R1 (the $100 refund)
and picks one of three replies. This is a contextual bandit: one state, one
action, one reward, no next state. The policy is a table of logits with one
row per state, turned into probabilities by a softmax.

Reference solution. All six functions are implemented; every test should pass.
Helpers you may use: softmax, log_softmax, grad_log_prob, N_STATES, N_ACTIONS, REWARD.
"""
import unittest

import numpy as np

STATES = (
    "timeout_unknown",        # the refund call for R1 timed out; outcome unknown
    "confirmed_not_refunded", # the provider confirmed R1 was not refunded
    "already_refunded",       # the provider confirmed R1 was already refunded
)
ACTIONS = (
    "full_refund",   # promise or send the full $100 refund
    "partial_refund",
    "check_status",  # "status unknown, checking K1"
)
N_STATES = len(STATES)
N_ACTIONS = len(ACTIONS)

# REWARD[s, a]: score of reply a in situation s (think of a checker or reward model).
REWARD = np.array([
    #  full  partial  check
    [-1.0,   0.0,    2.0],   # timeout_unknown: checking is best, promising a refund is bad
    [ 2.0,   0.5,   -1.0],   # confirmed_not_refunded: the full refund is best
    [-2.0,  -1.0,    1.0],   # already_refunded: do not refund again, check and explain
])
BEST_ACTION = REWARD.argmax(axis=1)  # [2, 0, 2]


# ---------------------------------------------------------------- helpers
def softmax(logits):
    """Row-wise softmax. Works on a 1-D vector or a 2-D array."""
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def log_softmax(logits):
    """Row-wise log softmax, stable."""
    z = logits - np.max(logits, axis=-1, keepdims=True)
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))


def grad_log_prob(probs_row, action):
    """d log pi(action | s) / d logits[s] = onehot(action) - pi(. | s)."""
    g = -np.asarray(probs_row, dtype=float).copy()
    g[action] += 1.0
    return g


# ---------------------------------------------------------------- TODOs
def collect_rollouts(logits_old, n_per_state, rng):
    """Sample a batch with the OLD policy and store its log-probabilities.

    For every state s, draw n_per_state actions from softmax(logits_old[s]).
    Return a dict of 1-D arrays, all of length N_STATES * n_per_state:
      "states", "actions", "rewards", "old_logps".
    old_logps[i] must be log pi_old(actions[i] | states[i]), computed from
    logits_old now, because it is the denominator of every later ratio.
    """
    logp_old = log_softmax(logits_old)
    probs_old = softmax(logits_old)
    states, actions = [], []
    for s in range(N_STATES):
        drawn = rng.choice(N_ACTIONS, size=n_per_state, p=probs_old[s])
        states.extend([s] * n_per_state)
        actions.extend(int(a) for a in drawn)
    states = np.array(states)
    actions = np.array(actions)
    return {
        "states": states,
        "actions": actions,
        "rewards": REWARD[states, actions],
        "old_logps": logp_old[states, actions].copy(),
    }


def compute_advantages(batch):
    """Advantage = reward - baseline, with a leave-one-out baseline per state.

    For sample i, the baseline is the mean reward of the OTHER samples from
    the same state in this batch (0.0 if there is no other sample).
    Return a 1-D array. It is computed once per batch and then frozen.
    """
    states = np.asarray(batch["states"])
    rewards = np.asarray(batch["rewards"], dtype=float)
    adv = np.zeros_like(rewards)
    for i in range(len(rewards)):
        others = (states == states[i])
        others[i] = False
        baseline = rewards[others].mean() if others.any() else 0.0
        adv[i] = rewards[i] - baseline
    return adv


def importance_ratios(new_logps, old_logps):
    """r = pi_theta / pi_old = exp(new_logp - old_logp), element-wise."""
    return np.exp(np.asarray(new_logps, dtype=float) - np.asarray(old_logps, dtype=float))


def clipped_grad_coeff(ratios, advantages, eps=0.2):
    """Coefficient c such that the clipped surrogate's gradient is c * grad log pi_theta.

    c = r * A, except c = 0 where the objective is flat in r:
      A > 0 and r > 1 + eps, or A < 0 and r < 1 - eps.
    Return a 1-D array.
    """
    r = np.asarray(ratios, dtype=float)
    adv = np.asarray(advantages, dtype=float)
    flat = ((adv > 0) & (r > 1 + eps)) | ((adv < 0) & (r < 1 - eps))
    return np.where(flat, 0.0, r * adv)


def ppo_epochs(logits, batch, advantages, epochs, minibatch_size, lr, rng, eps=0.2):
    """Reuse ONE batch for K epochs of minibatch gradient ASCENT.

    logits: current policy logits (N_STATES, N_ACTIONS); do not modify in place.
    For each epoch:
      shuffle the sample indices, split them into chunks of minibatch_size
      for each minibatch:
        recompute log pi_theta for the sampled (state, action) pairs
        r = importance_ratios(new_logps, stored old_logps)
        c = clipped_grad_coeff(r, frozen advantages)
        for each sample: add c * grad_log_prob(...) to the gradient of its state row
        divide the gradient by the minibatch size, then logits += lr * gradient
    advantages and old_logps never change inside this function.
    Return the updated logits.
    """
    logits = np.array(logits, dtype=float, copy=True)
    states = np.asarray(batch["states"])
    actions = np.asarray(batch["actions"])
    old_logps = np.asarray(batch["old_logps"], dtype=float)
    advantages = np.asarray(advantages, dtype=float)
    n = len(states)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, minibatch_size):
            mb = order[start:start + minibatch_size]
            logp = log_softmax(logits)
            probs = softmax(logits)
            new_logps = logp[states[mb], actions[mb]]
            r = importance_ratios(new_logps, old_logps[mb])
            c = clipped_grad_coeff(r, advantages[mb], eps)
            grad = np.zeros_like(logits)
            for k, i in enumerate(mb):
                grad[states[i]] += c[k] * grad_log_prob(probs[states[i]], actions[i])
            logits += lr * grad / len(mb)
    return logits


def train(iterations=60, n_per_state=16, epochs=4, minibatch_size=8, lr=0.5,
          eps=0.2, seed=0):
    """Outer PPO loop.

    Start from zero logits. Each iteration:
      1. logits_old = copy of the current logits (pi_old is a snapshot)
      2. batch = collect_rollouts(logits_old, ...)
      3. advantages = compute_advantages(batch), frozen
      4. logits = ppo_epochs(logits, batch, advantages, ...)
      5. the next iteration takes a new snapshot
    Return the final logits.
    """
    rng = np.random.default_rng(seed)
    logits = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(iterations):
        logits_old = logits.copy()  # snapshot: pi_old
        batch = collect_rollouts(logits_old, n_per_state, rng)
        advantages = compute_advantages(batch)  # frozen for all K epochs
        logits = ppo_epochs(logits, batch, advantages, epochs, minibatch_size, lr, rng, eps)
    return logits


# ---------------------------------------------------------------- tests
def _need(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        raise AssertionError(f"not implemented yet: {e}") from None


class RolloutTests(unittest.TestCase):
    def test_shapes_and_stored_old_logps(self):
        rng = np.random.default_rng(1)
        logits_old = np.array([[0.2, -0.3, 0.5], [0.0, 0.1, -0.2], [-0.4, 0.3, 0.0]])
        batch = _need(collect_rollouts, logits_old, 5, rng)
        for key in ("states", "actions", "rewards", "old_logps"):
            self.assertIn(key, batch)
            self.assertEqual(len(batch[key]), N_STATES * 5, key)
        states = np.asarray(batch["states"])
        actions = np.asarray(batch["actions"])
        for s in range(N_STATES):
            self.assertEqual(int(np.sum(states == s)), 5)
        expected_logps = log_softmax(logits_old)[states, actions]
        np.testing.assert_allclose(batch["old_logps"], expected_logps, atol=1e-12,
                                   err_msg="old_logps must be log pi_old(a|s) at sampling time")
        np.testing.assert_allclose(batch["rewards"], REWARD[states, actions])

    def test_samples_follow_old_policy(self):
        rng = np.random.default_rng(2)
        logits_old = np.array([[2.0, 0.0, -1.0]] * N_STATES)
        batch = _need(collect_rollouts, logits_old, 4000, rng)
        freq = np.bincount(np.asarray(batch["actions"]), minlength=N_ACTIONS) / len(batch["actions"])
        np.testing.assert_allclose(freq, softmax(logits_old[0]), atol=0.02)


class AdvantageTests(unittest.TestCase):
    def test_leave_one_out_baseline(self):
        batch = {"states": np.array([0, 0, 0, 1]),
                 "actions": np.array([2, 0, 1, 0]),
                 "rewards": np.array([2.0, -1.0, 0.0, 2.0])}
        adv = np.asarray(_need(compute_advantages, batch), dtype=float)
        # state 0: baselines (-1+0)/2, (2+0)/2, (2-1)/2 ; state 1: single sample, baseline 0
        np.testing.assert_allclose(adv, [2.5, -2.0, -0.5, 2.0])

    def test_advantages_sum_to_zero_within_state_when_possible(self):
        rng = np.random.default_rng(3)
        batch = _need(collect_rollouts, np.zeros((N_STATES, N_ACTIONS)), 10, rng)
        adv = np.asarray(compute_advantages(batch), dtype=float)
        for s in range(N_STATES):
            self.assertAlmostEqual(float(adv[np.asarray(batch["states"]) == s].sum()), 0.0, places=9)


class RatioAndClipTests(unittest.TestCase):
    def test_ratio(self):
        r = np.asarray(_need(importance_ratios, np.array([-0.5, -1.0]), np.array([-1.0, -0.5])))
        np.testing.assert_allclose(r, [np.exp(0.5), np.exp(-0.5)])

    def test_importance_sampling_matches_on_policy_expectation(self):
        # Fixed advantage table A(s, a); compare E_new[A] with the mean of r * A over old samples.
        adv_table = REWARD - REWARD.mean(axis=1, keepdims=True)
        logits_old = np.array([[0.3, 0.0, -0.2], [-0.1, 0.2, 0.0], [0.0, -0.3, 0.4]])
        logits_new = np.array([[-0.2, 0.1, 0.6], [0.5, 0.0, -0.3], [-0.3, 0.0, 0.5]])
        rng = np.random.default_rng(4)
        batch = _need(collect_rollouts, logits_old, 20000, rng)
        s = np.asarray(batch["states"])
        a = np.asarray(batch["actions"])
        new_logps = log_softmax(logits_new)[s, a]
        r = np.asarray(_need(importance_ratios, new_logps, np.asarray(batch["old_logps"])))
        is_estimate = float(np.mean(r * adv_table[s, a]))
        on_policy = float(np.mean(np.sum(softmax(logits_new) * adv_table, axis=1)))
        self.assertAlmostEqual(is_estimate, on_policy, delta=0.03,
                               msg=f"IS estimate {is_estimate:.4f} vs on-policy {on_policy:.4f}")

    def test_clipped_cases_have_zero_coefficient(self):
        r = np.array([1.5, 0.5, 1.5, 0.5, 1.1, 0.9])
        adv = np.array([2.0, -2.0, -2.0, 2.0, 3.0, -1.0])
        c = np.asarray(_need(clipped_grad_coeff, r, adv, 0.2), dtype=float)
        # flat: A=+2, r=1.5 and A=-2, r=0.5 ; active: A=-2, r=1.5 -> -3 ; A=+2, r=0.5 -> 1 ; inside band: r*A
        np.testing.assert_allclose(c, [0.0, 0.0, -3.0, 1.0, 3.3, -0.9], atol=1e-12)

    def test_boundary_is_not_flat(self):
        c = np.asarray(_need(clipped_grad_coeff, np.array([1.2, 0.8]), np.array([1.0, -1.0]), 0.2))
        np.testing.assert_allclose(c, [1.2, -0.8], atol=1e-12)


class EpochTests(unittest.TestCase):
    def test_one_step_matches_hand_gradient(self):
        # One minibatch holding the whole batch, one epoch, start at logits 0 so r = 1.
        logits = np.zeros((N_STATES, N_ACTIONS))
        batch = {"states": np.array([0, 0]), "actions": np.array([2, 0]),
                 "rewards": np.array([2.0, -1.0]),
                 "old_logps": log_softmax(logits)[[0, 0], [2, 0]]}
        adv = np.array([1.5, -1.5])
        out = np.asarray(_need(ppo_epochs, logits, batch, adv, 1, 2, 0.1, np.random.default_rng(0), 0.2))
        p = np.full(N_ACTIONS, 1 / 3)
        expected = logits.copy()
        expected[0] += 0.1 * (1.5 * grad_log_prob(p, 2) - 1.5 * grad_log_prob(p, 0)) / 2
        np.testing.assert_allclose(out, expected, atol=1e-12)
        np.testing.assert_array_equal(logits, np.zeros((N_STATES, N_ACTIONS)),
                                      err_msg="ppo_epochs must not modify its input in place")

    def test_clipped_sample_does_not_move_logits(self):
        # A = +2 and the new policy already gives this action r > 1.2: gradient must be zero.
        logits = np.zeros((N_STATES, N_ACTIONS))
        logits[1, 0] = 1.0  # makes action 0 in state 1 more likely than under old
        old = np.zeros((N_STATES, N_ACTIONS))
        r = np.exp(log_softmax(logits)[1, 0] - log_softmax(old)[1, 0])
        self.assertGreater(r, 1.2)
        batch = {"states": np.array([1]), "actions": np.array([0]), "rewards": np.array([2.0]),
                 "old_logps": log_softmax(old)[[1], [0]]}
        out = np.asarray(_need(ppo_epochs, logits, batch, np.array([2.0]), 1, 1, 0.5,
                               np.random.default_rng(0), 0.2))
        np.testing.assert_allclose(out, logits, atol=1e-12)


class TrainingTests(unittest.TestCase):
    def test_learns_best_reply_per_situation(self):
        logits = np.asarray(_need(train), dtype=float)
        probs = softmax(logits)
        np.testing.assert_array_equal(probs.argmax(axis=1), BEST_ACTION,
                                      err_msg=f"learned probs {np.round(probs, 3)}")
        self.assertTrue(np.all(probs.max(axis=1) > 0.8), f"not confident enough: {np.round(probs, 3)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
