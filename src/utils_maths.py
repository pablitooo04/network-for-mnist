import math


def matrix_vector_product(A: list[list[float]], v: list[float]) -> list[float]:
    return [
        sum(j * comp for j, comp in zip(row, v)) for row in A
    ]


def relu(k: float) -> float:
    return 0.0 if k < 0 else k


def softmax(u: list[float]) -> list[float]:
    max_x = max(u)
    exps = [math.exp(x - max_x) for x in u]
    sum_exps = sum(exps)
    return [j / sum_exps for j in exps]
