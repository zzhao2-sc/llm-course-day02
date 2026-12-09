"""Day 6: GPU memory ledger; plain Python arithmetic, no GPU needed.
Run: python3 day6_memory_practice.py
Implement the three functions; the tests intentionally fail until you do.
All sizes are decimal: 1 GB = 10**9 bytes.
"""
import unittest


def adam_static_bytes(n_params, weight_bytes=4, grad_bytes=4, moment_bytes=4, master_bytes=0):
    """Static bytes for training with Adam: per parameter one weight, one
    gradient, TWO moments (first and second), plus an optional master copy
    of the weights (master_bytes, 0 when there is none).
    Raise ValueError when n_params is negative.
    """
    raise NotImplementedError("Implement adam_static_bytes")


def activation_bytes(batch, seq_len, hidden, layers, values_per_layer, bytes_per_value):
    """Simplified activation estimate:
    batch * seq_len * hidden * layers * values_per_layer * bytes_per_value.
    values_per_layer is a teaching stand-in for how many hidden-sized tensors
    each layer keeps for the backward pass.
    """
    raise NotImplementedError("Implement activation_bytes")


def peak_per_gpu_gb(static_bytes, act_bytes, buffer_bytes, n_gpus=1, shard_static=False):
    """Rough peak on ONE GPU in decimal GB, assuming everything is resident at
    once. When shard_static is True the static bytes are split evenly across
    n_gpus; activations and buffers are per GPU and never split.
    Raise ValueError when n_gpus < 1.
    """
    raise NotImplementedError("Implement peak_per_gpu_gb")


GB = 10 ** 9


class StaticTests(unittest.TestCase):
    def test_one_billion_fp32_adam(self):
        self.assertEqual(adam_static_bytes(10 ** 9), 16 * GB)

    def test_mixed_precision_with_master(self):
        b = adam_static_bytes(10 ** 9, weight_bytes=2, grad_bytes=2, moment_bytes=4, master_bytes=4)
        self.assertEqual(b, 16 * GB)

    def test_learner_a_three_billion(self):
        b = adam_static_bytes(3 * 10 ** 9, weight_bytes=2, grad_bytes=2, moment_bytes=4, master_bytes=4)
        self.assertEqual(b, 48 * GB)

    def test_two_moments_not_one(self):
        self.assertEqual(adam_static_bytes(1, 0, 0, 1, 0), 2)

    def test_negative(self):
        with self.assertRaises(ValueError):
            adam_static_bytes(-1)


class ActivationTests(unittest.TestCase):
    def test_refund_example(self):
        b = activation_bytes(4, 1024, 2048, 24, 15, 2)
        self.assertAlmostEqual(b / GB, 6.039797760, places=6)

    def test_checkpointing_keeps_one_value(self):
        full = activation_bytes(4, 1024, 2048, 24, 15, 2)
        ckpt = activation_bytes(4, 1024, 2048, 24, 1, 2)
        self.assertAlmostEqual(full / ckpt, 15)
        self.assertAlmostEqual(ckpt / GB, 0.402653184, places=6)

    def test_linear_in_sequence(self):
        self.assertEqual(activation_bytes(1, 2048, 8, 2, 3, 2), 2 * activation_bytes(1, 1024, 8, 2, 3, 2))


class PeakTests(unittest.TestCase):
    def test_single_gpu(self):
        self.assertAlmostEqual(peak_per_gpu_gb(16 * GB, 6 * GB, 2 * GB), 24.0)

    def test_two_gpus_sharded(self):
        self.assertAlmostEqual(peak_per_gpu_gb(16 * GB, 6 * GB, 2 * GB, n_gpus=2, shard_static=True), 16.0)

    def test_two_gpus_not_sharded(self):
        self.assertAlmostEqual(peak_per_gpu_gb(16 * GB, 6 * GB, 2 * GB, n_gpus=2, shard_static=False), 24.0)

    def test_bad_gpu_count(self):
        with self.assertRaises(ValueError):
            peak_per_gpu_gb(1, 1, 1, n_gpus=0)


if __name__ == "__main__":
    unittest.main()
