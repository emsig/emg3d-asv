"""Benchmarks for emg3d.meshes."""
import emg3d

from ._common import HAS_CENTER_ON_EDGE, SUITE_VERSION


class ConstructMesh:
    """Automatic gridding for a deep-sea survey (1 Hz).

    Properties: centre (sea water), x-, x+, y-, y+ (sediments), z- (sediments),
    z+ (sea water). Only options that exist since v1.0.0; `center_on_edge`
    (from v1.5) is set to True, the behaviour before v1.10.0, so the grid is
    the same in all versions.
    """
    version = SUITE_VERSION

    def time_construct_mesh(self):
        emg3d.construct_mesh(
                frequency=1.0, properties=[0.3, 1, 1, 1, 1, 1, 0.3],
                center=(0, 0, 50),
                domain=([-5000, 5000], [-3000, 3000], [-3000, 1000]),
                min_width_limits=[20, 200], lambda_from_center=True,
                **({'center_on_edge': True} if HAS_CENTER_ON_EDGE else {}))
