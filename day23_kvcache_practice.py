"""Day 23: KV-cache memory for serving.
Plain Python, no model. Run: python3 day23_kvcache_practice.py
Implement the three functions; the tests intentionally fail until you do.

MiB = 2**20 bytes, GiB = 2**30 bytes.
"""
import unittest

MIB, GIB = 2 ** 20, 2 ** 30


def kv_bytes(layers, kv_heads, head_dim, bytes_per_elem, tokens):
    """2 * layers * tokens * kv_heads * head_dim * bytes_per_elem.
    tokens is the total number of cached tokens across the batch.
    Raise ValueError if any argument is negative.
    """
    raise NotImplementedError("Implement kv_bytes")


def max_requests(free_bytes, tokens_per_request, per_token_bytes):
    """How many whole requests of tokens_per_request tokens fit in
    free_bytes of cache memory (round down). Return 0 if none fit.
    """
    raise NotImplementedError("Implement max_requests")


def paged_slots(lengths, block):
    """Each request is given whole blocks of `block` token slots. Return the
    total number of token slots allocated for all requests. A request of
    length 0 uses no blocks.
    """
    raise NotImplementedError("Implement paged_slots")


MODEL = dict(layers=32, kv_heads=8, head_dim=128, bytes_per_elem=2)


class KVTests(unittest.TestCase):
    def test_deep_example(self):
        self.assertEqual(kv_bytes(tokens=4096, **MODEL), 536870912)
        self.assertEqual(kv_bytes(tokens=4096, **MODEL) // MIB, 512)

    def test_per_token(self):
        self.assertEqual(kv_bytes(tokens=1, **MODEL), 128 * 1024)

    def test_challenge(self):
        self.assertEqual(kv_bytes(tokens=8 * 8192, **MODEL), 8 * GIB)

    def test_learner_a_no_gqa(self):
        m = dict(MODEL, kv_heads=32)
        self.assertEqual(kv_bytes(tokens=4096, **m) // MIB, 2048)

    def test_negative(self):
        with self.assertRaises(ValueError):
            kv_bytes(32, 8, 128, 2, -1)


class FitTests(unittest.TestCase):
    def test_variant(self):
        self.assertEqual(max_requests(20 * GIB, 4096, 128 * 1024), 40)

    def test_rounds_down(self):
        self.assertEqual(max_requests(20 * GIB - 1, 4096, 128 * 1024), 39)
        self.assertEqual(max_requests(100, 4096, 128 * 1024), 0)


class PagedTests(unittest.TestCase):
    def test_learner_b(self):
        self.assertEqual(paged_slots([4100, 16, 1], 16), 4144)

    def test_exact_and_empty(self):
        self.assertEqual(paged_slots([32, 0], 16), 32)
        self.assertEqual(paged_slots([], 16), 0)


if __name__ == "__main__":
    unittest.main()
