"""Day 8: tensor and pipeline parallel arithmetic with Python lists; no GPUs.
Run: python3 day8_parallel_practice.py
Implement the three functions; the tests intentionally fail until you do.
A matrix is a list of rows, e.g. [[1, 2], [3, 4]].
"""
import unittest


def matmul(A, B):
    """Provided: plain matrix multiply of lists of rows."""
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def relu(M):
    """Provided: element-wise max(0, x)."""
    return [[max(0, v) for v in row] for row in M]


def column_split(W, parts):
    """Split W (n rows by k columns) into `parts` blocks of equal column width,
    left to right. Each block is a list of rows. Raise ValueError when k is
    not divisible by parts.
    """
    raise NotImplementedError("Implement column_split")


def tp_mlp(X, W1, W2, parts):
    """Simulate a tensor-parallel MLP on `parts` GPUs and return the output.
    GPU i holds column block i of W1 and the MATCHING row block i of W2.
    Each GPU computes relu(X @ W1_block) @ W2_block, a partial sum with the
    full output shape; the result is the element-wise sum of all partials.
    It must equal matmul(relu(matmul(X, W1)), W2).
    Raise ValueError when parts does not divide the number of columns of W1.
    """
    raise NotImplementedError("Implement tp_mlp")


def bubble_fraction(stages, microbatches):
    """Idle share of a simple pipeline schedule: (p - 1) / (m + p - 1).
    Raise ValueError when either argument is below 1.
    """
    raise NotImplementedError("Implement bubble_fraction")


class SplitTests(unittest.TestCase):
    W = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [0, 1, 0, 1, 0, 1], [2, 2, 2, 2, 2, 2]]

    def test_two_parts_shapes(self):
        blocks = column_split(self.W, 2)
        self.assertEqual(len(blocks), 2)
        self.assertEqual([len(blocks[0]), len(blocks[0][0])], [4, 3])
        self.assertEqual(blocks[1][0], [4, 5, 6])

    def test_learner_a_three_parts(self):
        blocks = column_split(self.W, 3)
        self.assertEqual([(len(b), len(b[0])) for b in blocks], [(4, 2)] * 3)

    def test_column_parallel_matches(self):
        X = [[1, 0, 2, 1], [3, 1, 0, 0]]
        y0, y1 = (matmul(X, b) for b in column_split(self.W, 2))
        full = matmul(X, self.W)
        self.assertEqual([a + b for a, b in zip(y0, y1)], full)

    def test_uneven(self):
        with self.assertRaises(ValueError):
            column_split(self.W, 4)


class TpMlpTests(unittest.TestCase):
    X = [[1, -2, 3, 0], [0, 1, -1, 2]]
    W1 = [[1, -1, 2, 0, 1, -2], [0, 2, -1, 1, 1, 0], [1, 0, 1, -1, 0, 2], [-2, 1, 0, 1, 1, 1]]
    W2 = [[1, 0, 2, -1], [0, 1, 1, 0], [2, -1, 0, 1], [1, 1, 1, 1], [0, 2, -2, 1], [-1, 0, 1, 2]]

    def test_matches_single_gpu_two_parts(self):
        self.assertEqual(tp_mlp(self.X, self.W1, self.W2, 2), matmul(relu(matmul(self.X, self.W1)), self.W2))

    def test_matches_single_gpu_three_parts(self):
        self.assertEqual(tp_mlp(self.X, self.W1, self.W2, 3), matmul(relu(matmul(self.X, self.W1)), self.W2))

    def test_uneven_parts_raise(self):
        with self.assertRaises(ValueError):
            tp_mlp(self.X, self.W1, self.W2, 4)

    def test_relu_matters(self):
        no_relu = matmul(matmul(self.X, self.W1), self.W2)
        self.assertNotEqual(tp_mlp(self.X, self.W1, self.W2, 2), no_relu)


class BubbleTests(unittest.TestCase):
    def test_lesson_figure(self):
        self.assertAlmostEqual(bubble_fraction(2, 4), 0.2)

    def test_learner_b(self):
        self.assertAlmostEqual(bubble_fraction(4, 4), 3 / 7)
        self.assertAlmostEqual(bubble_fraction(4, 12), 0.2)

    def test_one_stage_has_no_bubble(self):
        self.assertEqual(bubble_fraction(1, 8), 0)

    def test_bad(self):
        with self.assertRaises(ValueError):
            bubble_fraction(0, 4)
        with self.assertRaises(ValueError):
            bubble_fraction(2, 0)
        with self.assertRaises(ValueError):
            bubble_fraction(-1, 4)
        with self.assertRaises(ValueError):
            bubble_fraction(3, -2)


if __name__ == "__main__":
    unittest.main()
