"""Day 7: FSDP collectives simulated with Python lists; no GPUs, no network.
Run: python3 day7_fsdp_practice.py
Implement the three functions; the tests intentionally fail until you do.
A "rank" is just an index into a list here.
"""
import unittest


def all_gather(shards):
    """shards[i] is the list of values that rank i owns.
    Return a list with one entry per rank; every entry is the full
    concatenation shards[0] + shards[1] + ... in rank order.
    Each rank must get its OWN list (changing one must not change another).
    """
    raise NotImplementedError("Implement all_gather")


def reduce_scatter(local_grads, op="sum"):
    """local_grads[i] is rank i's full local gradient list (same length L for
    every rank). Split positions into n equal contiguous chunks, n = number of
    ranks; rank i owns chunk i. Return a list where entry i is rank i's chunk,
    combined across ranks position by position with op "sum" or "mean".
    Raise ValueError when lengths differ, when L is not divisible by n,
    or when op is unknown.
    """
    raise NotImplementedError("Implement reduce_scatter")


def reshard_tradeoff(full_size, n_ranks, reshard_after_forward):
    """Return (resident_elements, all_gathers_per_step) for ONE layer on one
    rank between the forward and the backward pass.
    Resharding keeps only the own shard (full_size // n_ranks) and needs two
    all-gathers per step (before forward and before backward). Keeping the
    full parameters keeps full_size elements and needs one all-gather.
    """
    raise NotImplementedError("Implement reshard_tradeoff")


class AllGatherTests(unittest.TestCase):
    def test_two_ranks(self):
        self.assertEqual(all_gather([["W0"], ["W1"]]), [["W0", "W1"], ["W0", "W1"]])

    def test_independent_copies(self):
        out = all_gather([[1, 2], [3, 4]])
        out[0].append(99)
        self.assertEqual(out[1], [1, 2, 3, 4])

    def test_three_ranks_order(self):
        self.assertEqual(all_gather([[0], [1], [2]])[2], [0, 1, 2])


class ReduceScatterTests(unittest.TestCase):
    def test_lesson_numbers_sum(self):
        # positions: [W0, W1]; rank 0 local [2, 1], rank 1 local [4, 3]
        self.assertEqual(reduce_scatter([[2, 1], [4, 3]], "sum"), [[6], [4]])

    def test_lesson_numbers_mean(self):
        self.assertEqual(reduce_scatter([[2, 1], [4, 3]], "mean"), [[3], [2]])

    def test_learner_a_four_ranks(self):
        grads = [[1] * 4, [2] * 4, [3] * 4, [4] * 4]
        self.assertEqual(reduce_scatter(grads, "sum")[2], [10])
        self.assertEqual(reduce_scatter(grads, "mean")[2], [2.5])

    def test_chunks_larger_than_one(self):
        self.assertEqual(reduce_scatter([[1, 2, 3, 4], [10, 20, 30, 40]]), [[11, 22], [33, 44]])

    def test_errors(self):
        with self.assertRaises(ValueError):
            reduce_scatter([[1, 2], [1]])
        with self.assertRaises(ValueError):
            reduce_scatter([[1, 2, 3], [1, 2, 3]])
        with self.assertRaises(ValueError):
            reduce_scatter([[1, 2], [3, 4]], "max")


class TradeoffTests(unittest.TestCase):
    def test_reshard(self):
        self.assertEqual(reshard_tradeoff(8_000_000, 4, True), (2_000_000, 2))

    def test_keep(self):
        self.assertEqual(reshard_tradeoff(8_000_000, 4, False), (8_000_000, 1))


if __name__ == "__main__":
    unittest.main()
