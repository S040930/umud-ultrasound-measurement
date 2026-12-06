"""UMUD: measurement-oriented ultrasound muscle-architecture pipeline.

The package turns aponeurosis (APO) and fascicle (FASC) probability maps into
the three competition measurements — muscle thickness (MT), pennation angle
(PA) and fascicle length (FL) — in physical units, and provides the official
metric plus measurement-level fusion utilities.

Typical use::

    from umud import geometry
    result = geometry.measure(p_apo, p_fasc, mx=0.09, my=0.09)

See ``README.md`` for the full pipeline and ``docs/method.md`` for the
definitions and the experiments behind each default.
"""

__version__ = "0.1.0"

__all__ = ["geometry", "scale", "seg", "texture", "make_sub", "metrics", "fusion", "infer", "paths"]
