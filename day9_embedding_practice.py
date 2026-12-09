"""Day 9: embedding lookups and their communication ledger; plain Python, no GPUs.
Run: python3 day9_embedding_practice.py
Implement the three functions; the tests intentionally fail until you do.
An embedding table is a dict {row_id: [values]}.
"""
import unittest


def lookup_ledger_bytes(n_ranks, lookups_per_rank, id_bytes, dim, value_bytes):
    """Logical payload for remote lookups with no pooling and no dedup,
    counting every message once for the whole job. Per lookup: one ID out,
    one embedding vector back (dim * value_bytes), one gradient vector out in
    the backward pass (dim * value_bytes).
    """
    raise NotImplementedError("Implement lookup_ledger_bytes")


def pooled_sum(ids, table):
    """SUM pooling with deduplication. Look up each UNIQUE id once (the table
    may be a dict that records accesses, so do not read a row twice) and
    return (pooled_vector, counts) where counts is a dict {id: occurrences}.
    The pooled vector must equal the plain sum over all ids, repeats included.
    Raise ValueError for an empty id list.
    """
    raise NotImplementedError("Implement pooled_sum")


def pooled_backward(ids, grad):
    """Given the ids of one SUM-pooled bag and the gradient of the pooled
    vector, return {id: gradient for that row}. A row that appeared k times
    gets k * grad.
    """
    raise NotImplementedError("Implement pooled_backward")


class CountingTable(dict):
    """A dict that counts how many times each row is read."""
    def __init__(self, *a):
        super().__init__(*a)
        self.reads = {}

    def __getitem__(self, k):
        self.reads[k] = self.reads.get(k, 0) + 1
        return super().__getitem__(k)


class LedgerTests(unittest.TestCase):
    def test_lesson_basic_review(self):
        self.assertEqual(lookup_ledger_bytes(8, 100_000, 8, 128, 4), 825_600_000)

    def test_learner_a(self):
        self.assertEqual(lookup_ledger_bytes(4, 50_000, 8, 64, 4), 104_000_000)

    def test_one_lookup(self):
        self.assertEqual(lookup_ledger_bytes(1, 1, 8, 128, 4), 1032)


class PooledSumTests(unittest.TestCase):
    def make(self):
        return CountingTable({i: [float(i), float(10 * i)] for i in range(1, 10)})

    def test_lesson_ids(self):
        ids = [7, 7, 7, 3, 3, 1, 2, 4, 5, 6]
        table = self.make()
        vec, counts = pooled_sum(ids, table)
        plain = [sum(dict.__getitem__(table, i)[d] for i in ids) for d in range(2)]
        self.assertEqual(vec, plain)
        self.assertEqual(counts[7], 3)
        self.assertEqual(counts[3], 2)
        self.assertEqual(len(counts), 7)

    def test_each_row_read_once(self):
        table = self.make()
        pooled_sum([7, 7, 7, 3, 3, 1], table)
        self.assertTrue(all(v == 1 for v in table.reads.values()))
        self.assertEqual(len(table.reads), 3)

    def test_empty(self):
        with self.assertRaises(ValueError):
            pooled_sum([], self.make())


class BackwardTests(unittest.TestCase):
    def test_learner_b(self):
        self.assertEqual(pooled_backward([5, 5, 2], [1.0, -1.0]), {5: [2.0, -2.0], 2: [1.0, -1.0]})

    def test_lesson_counts(self):
        g = pooled_backward([7, 7, 7, 3, 3, 1], [0.5])
        self.assertEqual(g, {7: [1.5], 3: [1.0], 1: [0.5]})


if __name__ == "__main__":
    unittest.main()
