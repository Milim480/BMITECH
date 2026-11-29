"""Recoding helpers shared by questionnaire analyses."""

def keep_range(series, low, high):
    return series.where(series.between(low, high))

def from_code(series, mapping):
    return series.map(mapping).astype(float)

def direction(value):
    return "+" if value > 0 else "-" if value < 0 else "0"
