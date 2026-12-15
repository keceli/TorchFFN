TorchFFN
========

TorchFFN implements Flood-Filling Networks for 3D volumetric segmentation.
The package contains a model, training loop, moving-field-of-view inference
engine, and data utilities.

Installation
------------

Install from a checkout with optional data and development dependencies::

   python -m pip install -e ".[data,dev]"

Run the synthetic example::

   python examples/basic_usage.py

The example uses a randomly initialized model to demonstrate the inference
API. Its predictions are not a measure of segmentation accuracy.

Command-line tools
------------------

The installed package provides ``ffn-train``, ``ffn-infer``, and
``ffn-benchmark``. Run each command with ``--help`` for its arguments.
Configuration files are included in ``torchffn/configs/``.

Tests
-----

Run the repository tests from the checkout::

   python -m pytest torchffn/tests/

Source and issue reports
------------------------

See the `source repository <https://github.com/keceli/TorchFFN>`_ and
`issue tracker <https://github.com/keceli/TorchFFN/issues>`_.
