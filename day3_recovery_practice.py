"""Day 3: sequential in-memory crash-recovery mock; NOT a production system.
Run: python3 day3_recovery_practice.py
Implement recover() and accept_write(); tests intentionally fail until you do.
"""
import unittest

PROVIDER_STATUSES = {"succeeded", "failed", "pending", "unknown", "not_found"}


def recover(local_state, provider_status):
    """Return a NEW task-state dict after checking the provider. Never resend.

    local_state has the keys: "task_id", "status", "pending_operation_id",
    "version". Do not modify the caller's dict.

    Rules:
    - If pending_operation_id is None, return an unchanged copy.
    - provider_status "succeeded": status becomes "succeeded" and
      pending_operation_id becomes None.
    - provider_status "failed" (a confirmed failure): status becomes "failed"
      and pending_operation_id becomes None.
    - provider_status "pending", "unknown" or "not_found": status becomes
      "handoff" and pending_operation_id is kept, so a person can investigate.
    - Any other provider_status: raise ValueError.
    - Never create a new operation ID and never change "version".
    """
    raise NotImplementedError("Implement recover without resending")


def accept_write(highest_token_seen, request_token):
    """Model a provider that checks fencing tokens.

    Return True if request_token is equal to or greater than
    highest_token_seen (the write is accepted), otherwise False
    (the write comes from a stale lease holder and is rejected).
    """
    raise NotImplementedError("Implement the fencing-token check")


def make_state(pending="K1", status="running", version=7):
    return {"task_id": "refund-100", "status": status,
            "pending_operation_id": pending, "version": version}


class RecoveryTests(unittest.TestCase):
    def test_provider_succeeded_clears_pending(self):
        result = recover(make_state(), "succeeded")
        self.assertEqual(result["status"], "succeeded")
        self.assertIsNone(result["pending_operation_id"])
        self.assertEqual(result["version"], 7)

    def test_provider_confirmed_failure(self):
        result = recover(make_state(), "failed")
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["pending_operation_id"])

    def test_unconfirmed_outcomes_keep_operation_and_hand_off(self):
        for provider_status in ("pending", "unknown", "not_found"):
            result = recover(make_state(), provider_status)
            self.assertEqual(result["status"], "handoff", provider_status)
            self.assertEqual(result["pending_operation_id"], "K1", provider_status)

    def test_no_pending_operation_is_unchanged(self):
        state = make_state(pending=None, status="completed")
        result = recover(state, "succeeded")
        self.assertEqual(result, state)
        self.assertIsNot(result, state)

    def test_caller_state_is_not_modified(self):
        state = make_state()
        before = dict(state)
        recover(state, "succeeded")
        self.assertEqual(state, before)

    def test_invalid_provider_status_raises(self):
        with self.assertRaises(ValueError):
            recover(make_state(), "maybe")


class FencingTests(unittest.TestCase):
    def test_newer_token_is_accepted(self):
        self.assertTrue(accept_write(33, 34))

    def test_equal_token_is_accepted(self):
        self.assertTrue(accept_write(34, 34))

    def test_older_token_is_rejected(self):
        self.assertFalse(accept_write(34, 33))


if __name__ == "__main__":
    unittest.main()
