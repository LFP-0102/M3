import numpy as np

from vq_order_model.evaluation.event_encoding import paper_to_engine_event, engine_to_paper_event


def test_paper_event_is_converted_only_at_engine_boundary():
    paper = np.array([0.1, 2.0, 0.5, 1.0, 1.0], dtype=np.float32)
    engine = paper_to_engine_event(paper)
    np.testing.assert_allclose(engine, np.array([0.1, 2.0, 0.5, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(engine_to_paper_event(engine), paper)

