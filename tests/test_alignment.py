from __future__ import annotations

import unittest

import numpy as np

from seed_transfer.alignment import align_proxy_trials, align_public_trials, video_and_offset


class AlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(4)
        self.subjects = np.repeat(np.asarray(["HC01", "DEP01"], dtype=str), 40)
        self.trial_ids = np.tile(np.arange(1, 41, dtype=np.int64), 2)
        self.x = rng.normal(size=(80, 3, 32)).astype(np.float32)

    def test_video_offset_mapping(self) -> None:
        video, offset = video_and_offset(np.asarray([1, 5, 6, 20, 21, 25, 40]))
        np.testing.assert_array_equal(video, [1, 1, 2, 4, 5, 5, 8])
        np.testing.assert_array_equal(offset, [0, 4, 0, 4, 0, 4, 4])

    def test_ea8_requires_exactly_eight_trials_per_subject_offset(self) -> None:
        aligned = align_proxy_trials(self.x, self.subjects, self.trial_ids, mode="ea-8")
        self.assertEqual(aligned.shape, self.x.shape)
        with self.assertRaisesRegex(ValueError, "exactly 8 trials"):
            align_proxy_trials(self.x[1:], self.subjects[1:], self.trial_ids[1:], mode="ea-8")

    def test_ea40_is_explicit_diagnostic_mode(self) -> None:
        aligned = align_proxy_trials(
            self.x,
            self.subjects,
            self.trial_ids,
            mode="ea-40",
            trace_normalize=False,
            shrinkage=0.01,
        )
        self.assertEqual(aligned.dtype, np.float32)
        self.assertFalse(np.allclose(aligned, self.x))

    def test_public_ea_requires_transductive_flag_and_eight_trials(self) -> None:
        public_x = self.x[:16]
        public_subjects = np.repeat(np.asarray(["P_test1", "P_test2"]), 8)
        with self.assertRaises(PermissionError):
            align_public_trials(
                public_x,
                public_subjects,
                allow_transductive_subject_stats=False,
            )
        aligned = align_public_trials(
            public_x,
            public_subjects,
            allow_transductive_subject_stats=True,
        )
        self.assertEqual(aligned.shape, public_x.shape)


if __name__ == "__main__":
    unittest.main()
