"""
Dataset loader for the Deep-ML MeanFlow project.

This module supplies the small interface expected by scaffold.py:

    d = dml_data.load("sklearn-digits")
    d.data
    d.target

The scikit-learn digits dataset is bundled with scikit-learn, so no
separate dataset download or local dataset file is required.
"""


def load(name):
    """
    Load a supported dataset.

    Args:
        name: Dataset identifier. Currently supports "sklearn-digits".

    Returns:
        scikit-learn Bunch containing:
            - data: NumPy array of shape (1797, 64), pixel values 0..16
            - target: NumPy array of shape (1797,), digit labels 0..9

    Raises:
        ValueError: If the requested dataset name is unsupported.
        ImportError: If scikit-learn is not installed.
    """
    if name != "sklearn-digits":
        raise ValueError(
            f"Unsupported dataset {name!r}. "
            "Available dataset: 'sklearn-digits'."
        )

    try:
        from sklearn.datasets import load_digits
    except ImportError as exc:
        raise ImportError(
            "The MeanFlow digit experiment requires scikit-learn. "
            "Install it with: python -m pip install scikit-learn"
        ) from exc

    # load_digits() uses scikit-learn's packaged 8x8 handwritten digits data.
    # Return its Bunch directly because scaffold.py expects .data and .target.
    return load_digits()
