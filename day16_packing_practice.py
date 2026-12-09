"""Day 16: packing SFT examples into fixed-length blocks.
Plain Python, no model and no tokenizer. Run: python3 day16_packing_practice.py
Implement the three functions; the tests intentionally fail until you do.

An example is described only by its length in tokens. In a packed row the
examples sit end to end in the order given.
"""
import unittest


def first_fit_pack(lengths, block):
    """First-fit decreasing. Visit examples from longest to shortest (ties:
    lower index first) and put each into the first block that still has room;
    open a new block when none has room. Return a list of blocks, each a list
    of example indices in the order they were placed.
    Raise ValueError if any example is longer than block.
    """
    raise NotImplementedError("Implement first_fit_pack")


def position_ids(lengths):
    """Position IDs for one packed row: they restart at 0 for every example.
    position_ids([3, 2]) == [0, 1, 2, 0, 1]
    """
    raise NotImplementedError("Implement position_ids")


def label_mask(lengths, prompt_lens):
    """Loss mask for one packed row, one bool per position t.
    mask[t] is True only when token t+1 exists, belongs to the SAME example as
    token t, and is a response token of that example (its index inside the
    example is >= that example's prompt length). The last position is False.
    """
    raise NotImplementedError("Implement label_mask")


class PackTests(unittest.TestCase):
    def test_lesson(self):
        self.assertEqual(first_fit_pack([300, 250, 200, 150, 100], 512), [[0, 2], [1, 3, 4]])

    def test_variant_two_examples(self):
        self.assertEqual(first_fit_pack([400, 300], 1024), [[0, 1]])
        self.assertEqual(first_fit_pack([400, 300], 512), [[0], [1]])

    def test_sorting_and_ties(self):
        self.assertEqual(first_fit_pack([100, 300, 300], 512), [[1, 0], [2]])

    def test_too_long(self):
        with self.assertRaises(ValueError):
            first_fit_pack([10, 600], 512)

    def test_exact_fit(self):
        self.assertEqual(first_fit_pack([256, 256], 512), [[0, 1]])


class PositionTests(unittest.TestCase):
    def test_lesson(self):
        self.assertEqual(position_ids([3, 2]), [0, 1, 2, 0, 1])

    def test_single_and_ones(self):
        self.assertEqual(position_ids([4]), [0, 1, 2, 3])
        self.assertEqual(position_ids([1, 1, 2]), [0, 0, 0, 1])


class LabelMaskTests(unittest.TestCase):
    def test_lesson_boundary(self):
        self.assertEqual(label_mask([3, 2], [1, 1]), [True, True, False, True, False])

    def test_learner_b(self):
        self.assertEqual(label_mask([2, 3], [1, 2]), [True, False, False, True, False])

    def test_boundary_without_prompts(self):
        self.assertEqual(label_mask([2, 2], [0, 0]), [True, False, True, False])

    def test_prompt_only_example(self):
        self.assertEqual(label_mask([2, 2], [2, 0]), [False, False, True, False])


if __name__ == "__main__":
    unittest.main()
