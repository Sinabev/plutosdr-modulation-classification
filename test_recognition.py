"""Check the saved model on clean, generated bursts without a WAV file or radio."""
import os
import unittest
from pathlib import Path

os.environ.setdefault('KERAS_BACKEND', 'torch')
import keras
from modem import MODES, FS, RADIO_FS, generated_message, analog_modulator, change_rate
from receiver import classify


class RecognitionTests(unittest.TestCase):
    def test_all_modulations(self):
        model = keras.models.load_model(Path(__file__).parent / 'examples/model.keras')
        for seed in (42, 43, 44, 45):
            for mode in MODES:
                with self.subTest(seed=seed, mode=mode):
                    message = generated_message(seed)
                    iq = change_rate(analog_modulator(message, mode), FS, RADIO_FS)
                    predicted, _, windows = classify(iq, RADIO_FS, model)
                    self.assertEqual(windows, 3)
                    self.assertEqual(predicted, mode)


if __name__ == '__main__':
    unittest.main(verbosity=2)
