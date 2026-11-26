import unittest
from order import calculate_total

class TestCalculateTotal(unittest.TestCase):
    def test_discount_0_percent(self):
        prices = [100, 50]
        discount_percent = 0
        self.assertEqual(calculate_total(prices, discount_percent), 150)

    def test_discount_100_percent(self):
        prices = [100, 50]
        discount_percent = 100
        self.assertEqual(calculate_total(prices, discount_percent), 0)

    def test_discount_negative(self):
        prices = [100, 50]
        discount_percent = -1
        with self.assertRaises(ValueError):
            calculate_total(prices, discount_percent)

    def test_discount_over_100(self):
        prices = [100, 50]
        discount_percent = 101
        with self.assertRaises(ValueError):
            calculate_total(prices, discount_percent)