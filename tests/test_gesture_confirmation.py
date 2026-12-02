import unittest

from vision import REQUIRED_STABLE_FRAMES, GestureConfirmation, HandDetection, distinct_hands


class GestureConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.left = HandDetection((20, 20, 140, 140), "P", 0.93)
        self.right = HandDetection((200, 30, 300, 130), "R", 0.96)
        self.confirmation = GestureConfirmation()

    def test_overlapping_rock_and_paper_count_as_one_hand(self):
        nested_rock = HandDetection((35, 45, 90, 110), "R", 0.85)
        for _ in range(REQUIRED_STABLE_FRAMES + 1):
            hands = distinct_hands([nested_rock, self.left])
            self.assertEqual(hands, [self.left])
            self.assertIsNone(self.confirmation.update(hands))

    def test_confirms_in_screen_order_after_eight_stable_frames(self):
        for _ in range(REQUIRED_STABLE_FRAMES - 1):
            self.assertIsNone(self.confirmation.update([self.right, self.left]))

        self.assertEqual(self.confirmation.update([self.left, self.right]), ["P", "R"])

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
                for _ in range(REQUIRED_STABLE_FRAMES - 1):
                    self.assertIsNone(confirmation.update([self.left, self.right]))
                self.assertIsNone(confirmation.update(interruption))
                for _ in range(REQUIRED_STABLE_FRAMES - 1):
                    self.assertIsNone(confirmation.update([self.left, self.right]))
                self.assertEqual(confirmation.update([self.left, self.right]), ["P", "R"])


if __name__ == "__main__":
    unittest.main()
