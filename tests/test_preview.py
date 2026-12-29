"""Regression checks for loading a clip before polygon selection."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app import edit_zone, load_video


class PreviewTests(unittest.TestCase):
    def test_load_and_clear_zone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'preview.avi')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()
            state, preview, metadata, message, _ = load_video(path, 0)
            self.assertIsNotNone(state, message)
            self.assertEqual(preview.shape, (120, 160, 3))
            self.assertIn('10.000 FPS', metadata)
            state, _, _, _ = edit_zone(state, 'default')
            state, preview, _, _ = edit_zone(state, 'clear')
            self.assertEqual(state['points'], [])
            self.assertFalse(state['closed'])
            self.assertEqual(preview.shape, (120, 160, 3))


if __name__ == '__main__':
    unittest.main()
