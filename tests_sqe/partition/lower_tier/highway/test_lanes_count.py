"""Lower tier, Highway (e in G2): partition of x3 = lanes_count."""
import pytest
from tests_sqe.helpers import make_env


@pytest.mark.xfail(reason="lanes_count <= 0 not validated; fails later in numpy", strict=True)
def test_negative_lanes_count_rejected():
    with pytest.raises(ValueError, match="lane"):
        make_env(vehicles_count=10, lanes_count=-13)