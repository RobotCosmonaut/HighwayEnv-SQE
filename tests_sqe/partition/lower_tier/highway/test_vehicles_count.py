"""Lower tier, Highway (e in G2): partition of x1 = vehicles_count."""
import pytest
from tests_sqe.helpers import make_env


@pytest.mark.xfail(reason="Negative vehicles_count accepted silently (no validation)", strict=True)
def test_negative_vehicles_count_rejected():
    with pytest.raises(ValueError):
        make_env(vehicles_count=-14, lanes_count=3)