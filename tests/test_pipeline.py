import numpy as np
from preprocessing.grayscale import convert_to_grayscale
from preprocessing.threshold import apply_threshold
from preprocessing.morph import apply_morphology

def test_grayscale():
    import numpy as np
    fake = np.zeros((100, 100, 3), dtype=np.uint8)
    result = convert_to_grayscale(fake)
    assert result.shape == (100, 100)

def test_threshold():
    fake_gray = np.zeros((100, 100), dtype=np.uint8)
    result = apply_threshold(fake_gray)
    assert result.shape == (100, 100)

def test_morphology():
    fake = np.zeros((100, 100), dtype=np.uint8)
    result = apply_morphology(fake)
    assert result.shape == (100, 100)