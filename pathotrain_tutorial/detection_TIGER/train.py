"""Usage: python train.py <config.yaml> [--resume runs/<exp>/checkpoints/last.ckpt]

    python train.py config.yaml            # segmentation
    python train.py config_detection.yaml  # lymphocyte detection

Runs ``python -m pathotrain.detection.train`` for an ``rfdetr:`` model and
``python -m pathotrain.segmentation.train`` otherwise; see those modules for the
config sections.
"""

import sys

from pathotrain.engine import load_config

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    if load_config(sys.argv[1])["model"]["name"].startswith("rfdetr:"):
        from pathotrain.detection.train import main
    else:
        from pathotrain.segmentation.train import main
    main()
