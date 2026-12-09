"""Day 13: padding, packing and attention-pair counts; plain Python, no model.
Run: python3 day13_seq_practice.py
Implement the three functions; the tests intentionally fail until you do.

lengths is a list of history lengths (number of events per customer).
Pair counts are simplified full-attention counts: L * L per sample.
"""
import unittest


def padding_stats(lengths, pad_to=None):
    """Return {"real": int, "positions": int, "efficiency": float or None}.
    Every sample is padded to pad_to, or to max(lengths) when pad_to is None.
    efficiency = real / positions; None when there are no positions.
    """
    raise NotImplementedError("Implement padding_stats")


def attention_pairs(lengths, layout):
    """Theoretical query-key pairs.
    layout "padded": every sample has length max(lengths).
    layout "packed": each sample attends only to itself.
    Raise ValueError for any other layout. Empty lengths give 0.
    """
    raise NotImplementedError("Implement attention_pairs")


def packed_mask(lengths, causal=True):
    """Mask for one packed row holding the samples end to end.
    mask[i][j] is True when query i may attend key j: same sample, and,
    when causal, j <= i.
    """
    raise NotImplementedError("Implement packed_mask")


T, F = True, False


class PaddingTests(unittest.TestCase):
    def test_lesson(self):
        self.assertEqual(padding_stats([100, 100, 100, 1000]), {"real": 1300, "positions": 4000, "efficiency": 0.325})

    def test_learner_a(self):
        r = padding_stats([50, 200, 250])
        self.assertEqual((r["real"], r["positions"]), (500, 750))
        self.assertAlmostEqual(r["efficiency"], 2 / 3)

    def test_pad_to(self):
        self.assertEqual(padding_stats([400, 300], pad_to=512)["positions"], 1024)

    def test_empty(self):
        self.assertEqual(padding_stats([]), {"real": 0, "positions": 0, "efficiency": None})


class PairTests(unittest.TestCase):
    def test_lesson(self):
        self.assertEqual(attention_pairs([100, 100, 100, 1000], "padded"), 4_000_000)
        self.assertEqual(attention_pairs([100, 100, 100, 1000], "packed"), 1_030_000)

    def test_learner_a(self):
        self.assertEqual(attention_pairs([50, 200, 250], "padded"), 187_500)
        self.assertEqual(attention_pairs([50, 200, 250], "packed"), 105_000)

    def test_bad_layout_and_empty(self):
        with self.assertRaises(ValueError):
            attention_pairs([3], "sparse")
        self.assertEqual(attention_pairs([], "padded"), 0)


class MaskTests(unittest.TestCase):
    def test_learner_b(self):
        self.assertEqual(packed_mask([2, 1]), [[T, F, F], [T, T, F], [F, F, T]])

    def test_not_causal(self):
        self.assertEqual(packed_mask([2, 1], causal=False), [[T, T, F], [T, T, F], [F, F, T]])

    def test_no_cross_sample_cells(self):
        m = packed_mask([2, 3, 2])
        seg = [0, 0, 1, 1, 1, 2, 2]
        for i in range(7):
            for j in range(7):
                if seg[i] != seg[j]:
                    self.assertFalse(m[i][j])
        self.assertEqual(sum(sum(r) for r in m), 3 + 6 + 3)


if __name__ == "__main__":
    unittest.main()
