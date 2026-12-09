from types import SimpleNamespace

import numpy as np
import pytest

from phymeo.training.goal_language import GoalLanguageTable


def test_instructions_follow_world_order_and_padding_marks_only_real_targets():
    torch = pytest.importorskip("torch")
    vectors = {s: np.array([i, -i], dtype=np.float32) for i, s in enumerate(
        ("left", "right", "near", "far"), start=1
    )}
    encoder = SimpleNamespace(dimension=2, model_id="fixture", revision="1",
                              pooling="fixture", encode=vectors.__getitem__)
    goal = SimpleNamespace(instructions_en=("left", "right"))
    target = SimpleNamespace(label_en="near", position=(1., 0., .5), yaw=0.,
                             half_extents=(.2, .1))
    other = SimpleNamespace(**{**vars(target), "label_en": "far"})
    scenes = {3: SimpleNamespace(goals=(goal,), targets=(target, other)),
              7: SimpleNamespace(goals=(goal,), targets=(target,))}
    table = GoalLanguageTable(encoder, scenes, (7, 3), "cpu", "en")
    obs = table.observe({3: goal, 7: goal}, {3: 1, 7: 0})
    torch.testing.assert_close(obs["instruction"], torch.tensor([[1., -1.], [2., -2.]]))
    assert obs["visible_target_mask"].tolist() == [[True, False], [True, True]]
    assert obs["visible_targets"][1, 1].tolist() == pytest.approx([4, -4, 1, 0, .5, 0, 1, .2, .1])
