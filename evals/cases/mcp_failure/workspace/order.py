def calculate_total(prices: list[float], discount_percent: float) -> float:
    return sum(prices) * (1 - discount_percent / 100)
