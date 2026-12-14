import numpy as np

from examples.eval_manifold import eligible_frames, projection_error


def test_projection_uses_uncentered_span_with_dependent_neighbors():
    neighbors = np.array([[[1, 1], [0, 0]], [[2, 2], [0, 0]]])
    distance, rank = projection_error([[3, 3], [0, 4]], neighbors)

    assert np.isclose(distance, 4)
    assert rank == 1


def test_reference_history_and_action_chunk_stay_inside_episode():
    frames = eligible_frames(np.array([5, 7, 13]), history=2, chunk=3)

    assert [indices.tolist() for indices in frames] == [[1, 2], [], [8, 9, 10]]
