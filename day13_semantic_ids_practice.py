"""Day 13: Semantic IDs and residual quantization for the store's products.
Requires NumPy. Run: python3 day13_semantic_ids_practice.py
Complete residual_quantize, then run the tests again.
"""

import numpy as np

# Illustrative 2-D vectors, not learned representations.
CODEBOOKS = [
    np.array([[3.0, 1.0], [-3.0, -1.0]]),
    np.array([[0.3, 0.2], [-0.3, -0.2]]),
    np.array([[-0.1, 0.05], [0.0, 0.12]]),
]


def residual_quantize(z, codebooks):
    # TODO: Start with a copy of z as the residual.
    # For each codebook, choose the nearest vector by squared distance,
    # record its index, and subtract that vector from the residual.
    # Return the tuple of codes, the sum of chosen vectors,
    # and the final residual.
    raise NotImplementedError


def test_residual_quantize():
    cases = [
        ("Running shoes", [3.2, 1.3], (0, 0, 0), [3.2, 1.25], [0.0, 0.05]),
        ("Trail shoes", [2.7, 0.9], (0, 1, 1), [2.7, 0.92], [0.0, -0.02]),
    ]
    for name, z, expected, approx, error in cases:
        codes, reconstructed, residual = residual_quantize(z, CODEBOOKS)
        assert codes == expected, (name, codes)
        np.testing.assert_allclose(reconstructed, approx, atol=1e-12)
        np.testing.assert_allclose(residual, error, atol=1e-12)
        np.testing.assert_allclose(reconstructed + residual, z, atol=1e-12)
        print(f"{name}: code={codes}, "
              f"sum={np.round(reconstructed, 2).tolist()}, "
              f"remaining={np.round(residual, 2).tolist()}")
    duplicate = residual_quantize([3.201, 1.301], CODEBOOKS)[0]
    assert duplicate == (0, 0, 0)
    print("Nearby running shoes:", duplicate)
    print("All tests passed.")



if __name__ == "__main__":
    test_residual_quantize()