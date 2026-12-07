import unittest

from game.round import SingleHandConfirmation
from players import Table, TableConsensus
from vision import REQUIRED_STABLE_SECONDS, GestureConfirmation, HandDetection, distinct_hands


class GestureConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.left = HandDetection((20, 20, 140, 140), "P", 0.93)
        self.right = HandDetection((200, 30, 300, 130), "R", 0.96)
        self.confirmation = GestureConfirmation()

    def test_overlapping_rock_and_paper_count_as_one_hand(self):
        nested_rock = HandDetection((35, 45, 90, 110), "R", 0.85)
        for observed_at in (0.0, 0.5, 1.0, 2.0):
            hands = distinct_hands([nested_rock, self.left])
            self.assertEqual(hands, [self.left])
            self.assertIsNone(self.confirmation.update(hands, observed_at))

    def test_confirms_in_screen_order_after_one_second(self):
        hands = [self.right, self.left]
        for observed_at in (0.0, 0.2, 0.73, 0.99):
            self.assertIsNone(self.confirmation.update(hands, observed_at))

        self.assertEqual(self.confirmation.update(hands, REQUIRED_STABLE_SECONDS), ["P", "R"])

    def test_table_and_kept_hand_require_a_full_second(self):
        table = Table(self.left, self.right, self.left, self.right)
        consensus = TableConsensus()
        self.assertFalse(consensus.update(table, 0.0))
        self.assertFalse(consensus.update(table, 0.99))
        self.assertFalse(consensus.update(None, 1.0))
        self.assertFalse(consensus.update(table, 2.0))
        self.assertTrue(consensus.update(table, 3.0))

        single = SingleHandConfirmation(["P"])
        self.assertIsNone(single.update([self.left], 0.0))
        self.assertIsNone(single.update([self.right], 0.8))
        self.assertIsNone(single.update([self.left], 1.0))
        self.assertIsNone(single.update([self.left], 1.99))
        self.assertEqual(single.update([self.left], 2.0), "P")

    def test_missing_extra_or_changed_gesture_restarts_streak(self):
        left_rock = HandDetection(self.left.bounds, "R", self.left.confidence)
        third_hand = HandDetection((330, 30, 430, 130), "S", 0.91)
        interruptions = (
            [self.left],
            [self.left, self.right, third_hand],
            [left_rock, self.right],
        )

        for interruption in interruptions:
            with self.subTest(interruption=interruption):
                confirmation = GestureConfirmation()
                self.assertIsNone(confirmation.update([self.left, self.right], 0.0))
                self.assertIsNone(confirmation.update([self.left, self.right], 0.9))
                self.assertIsNone(confirmation.update(interruption, 1.0))
                self.assertIsNone(confirmation.update([self.left, self.right], 1.5))
                self.assertIsNone(confirmation.update([self.left, self.right], 2.49))
                self.assertEqual(confirmation.update([self.left, self.right], 2.5), ["P", "R"])


if __name__ == "__main__":
    unittest.main()
