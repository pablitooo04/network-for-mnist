import csv
from utils_test import print_num
import random

DATA = "\033[1;32mDATA\033[0m"


class Num:
    def __init__(self, data: list[str]) -> None:
        self.data = list(map(int, data[1:]))
        self.label = int(data[0])

        self.normalized = [n / 255 for n in self.data]
        self.one_hot = [0 for i in range(10)]
        self.one_hot[int(self.label)] = 1

    def __repr__(self) -> str:
        return (
            "[Num]\n" +
            f"label: {self.label}\n" +
            f"lenght: {len(self.data)}\n" +
            print_num(self)
        )


def load_data(n1: int, n2: int) -> tuple[list[Num], list[Num]]:
    test, train = [], []

    if n1 > 0:

        with open("dataset/csv/mnist_test.csv", newline='') as csvfile:
            reader = csv.reader(csvfile, delimiter=',')
            next(reader)
            all_rows = list(reader)

        sampled_rows = random.sample(all_rows, min(n1, len(all_rows)))
        test = [Num(row) for row in sampled_rows]

        print(f"[{DATA}] Loaded {len(test)} samples for evaluation...")

    if n2 > 0:
        with open("dataset/csv/mnist_train.csv", newline='') as csvfile:
            reader = csv.reader(csvfile, delimiter=',')
            next(reader)
            all_rows = list(reader)

            sampled_rows = random.sample(all_rows, min(n2, len(all_rows)))
            train = [Num(row) for row in sampled_rows]

        print(f"[{DATA}] Loaded {len(train)} samples for training...")

    print()

    return (test, train)
