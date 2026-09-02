import numpy as np

from vq_order_model.training.data import audit_time_feature


def test_time_audit_reports_clip_exceedance_without_mutating_events():
    events = np.zeros((3, 5), dtype=np.float32)
    events[:, 2] = [0.1, 3.0, 17040.0]
    before = events.copy()
    stats = audit_time_feature(events, lower=0.0, upper=2.76)
    assert stats["outside_count"] == 2
    assert stats["max"] == 17040.0
    assert np.array_equal(events, before)

