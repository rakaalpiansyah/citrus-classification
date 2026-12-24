import unittest
from pathlib import Path

from src.main import CitrusClassifier


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = CitrusClassifier(Path(__file__).parent / "data" / "citrus.csv")
        cls.classifier.load_data()
        cls.classifier.preprocess_data()
        cls.classifier.train_and_evaluate()
        cls.sample = dict(diameter=8.0, weight=150, red=150, green=75, blue=20)

    def test_dictionary_order_does_not_change_prediction(self):
        shuffled = dict(reversed(self.sample.items()))
        for model in self.classifier.models:
            with self.subTest(model=model):
                predict = self.classifier.predict_new_data
                self.assertEqual(predict(self.sample, model), predict(shuffled, model))

    def test_incomplete_or_unexpected_features_are_rejected(self):
        for sample in [dict(weight=100), dict(self.sample, extra=1)]:
            with self.assertRaisesRegex(ValueError, "Fitur"):
                self.classifier.predict_new_data(sample)
