import unittest

import numpy as np

from gesture import load_model, winner


class GestureTests(unittest.TestCase):
    def test_all_matchups(self):
        moves = (0, 2, 5)  # 石头、剪刀、布
        expected = ((0, 1, 2), (2, 0, 1), (1, 2, 0))
        for i, first in enumerate(moves):
            for j, second in enumerate(moves):
                with self.subTest(first=first, second=second):
                    self.assertEqual(winner(first, second), expected[i][j])

    def test_other_gestures_have_no_result(self):
        for other in (1, 3, 4, 6, 7, 8, 9, None):
            for move in (0, 2, 5, other):
                self.assertIsNone(winner(move, other))
                self.assertIsNone(winner(other, move))

    def test_model(self):
        model = load_model()
        self.assertEqual(model.n_features_in_, 5)
        label = model.predict(np.zeros((1, 5)))[0]
        self.assertIn(label, range(10))


if __name__ == "__main__":
    unittest.main()
