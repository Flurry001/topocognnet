"""Evaluation and audit tools for Graph Refiner outputs. They use ground truth, so they are for offline
evaluation only and must not be imported by the inference path.

- ``gapcount``      count interior gaps (coverage 3 cm, min length 8 cm)
- ``summ``          per-map ``map_battery`` json files -> one line of summary metrics
- ``audit_dropped`` audit the edges removed by prune_spurs ``--dump-dropped``
"""
