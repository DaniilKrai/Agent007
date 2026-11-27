def calculate_total(prices: list[float], discount_percent: float) -> float:
    total = sum(prices) * (1 - discount_percent / 100)
    return round(total)
