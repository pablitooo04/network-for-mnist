from tqdm import trange
from typing import Any
import random
import math
import time

from load import Num, load_data
from utils_maths import matrix_vector_product, relu, softmax

ERROR = "\033[1;31mERROR\033[0m"
TRAIN = "\033[1;38;5;208mTRAIN\033[0m"

N_NEURON = 32

ForwardResults = dict[str, Any]


class DataClass:
    def __init__(self, n_samples_test: int, n_samples_train: int) -> None:
        self.test_samples, self.train_samples = n_samples_test, n_samples_train

        test, train = load_data(n_samples_test, n_samples_train)

        self.test_data: list[Num] = test
        self.train_data: list[Num] = train


class NeuralNetwork:
    def __init__(self) -> None:
        self.W1: list[list[float]] = [
            [random.gauss(0, math.sqrt(2 / 784)) for _ in range(784)]
            for _ in range(N_NEURON)
        ]
        self.W2: list[list[float]] = [
            [math.sqrt(2 / 32) for _ in range(784)]
            for _ in range(10)
        ]
        self.b1: list[float] = [0.0 for i in range(N_NEURON)]
        self.b2: list[float] = [0.0 for i in range(10)]

    def _forward(self, x: Num) -> ForwardResults:
        z1 = [
            v + b for v, b
            in zip(matrix_vector_product(self.W1, x.normalized), self.b1)
        ]
        a1 = [relu(z) for z in z1]

        z2 = [
            v + b for v, b in
            zip(matrix_vector_product(self.W2, a1), self.b2)
        ]
        a2 = softmax(z2)

        return {"z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def _back_propagation(self, num: Num, forward: ForwardResults,
                          lr: float = 0.01) -> None:
        grad_b2 = [
            forward["a2"][i] - (1.0 if i == num.label else 0.0)
            for i in range(10)]
        grad_w2 = [
            [grad_b2[i] * forward["a1"][j] for j in range(32)]
            for i in range(10)]

        da1 = [
            sum(self.W2[i][j] * grad_b2[i] for i in range(10))
            for j in range(32)]
        grad_b1 = [
            da1[j] if forward["z1"][j] > 0 else 0.0
            for j in range(32)]
        grad_w1 = [
            [grad_b1[j] * num.normalized[k]
             for k in range(784)] for j in range(32)]

        for i in range(10):
            self.b2[i] -= lr * grad_b2[i]
            for j in range(32):
                self.W2[i][j] -= lr * grad_w2[i][j]

        for j in range(32):
            self.b1[j] -= lr * grad_b1[j]
            for k in range(784):
                self.W1[j][k] -= lr * grad_w1[j][k]

    def train(self, epochs: int = 5,
              n_samples: int = 500, lr: float = 0.01) -> None:
        before = time.time()
        try:
            train_data: list[Num] = DataClass(0, n_samples).train_data
        except OSError:
            print("Error: Datasets not found!")
            print("try: make extract")
            return None

        print(f"[{TRAIN}] epochs: {epochs}, n_samples: {n_samples}")

        for epoch in range(epochs):
            random.shuffle(train_data)

            correct = 0
            total_loss = 0.0

            for i in trange(len(train_data), desc="running"):
                num = train_data[i]
                forward_results = self._forward(num)

                a2 = forward_results["a2"]
                pred = a2.index(max(a2))
                if pred == num.label:
                    correct += 1

                total_loss += -math.log(max(a2[num.label], 1e-12))

                self._back_propagation(num, forward_results, lr=lr)

            avg_acc = (correct / len(train_data)) * 100
            avg_loss = (total_loss / len(train_data))

            print(f"[EPOCH - {epoch + 1}/{epochs} RESULTS]")
            print(f"avg_accuracy:\t{avg_acc}%")
            print(f"avg_loss:\t{avg_loss}")
            print()

        print(f"TOTAL RUNTIME: {round(time.time() - before)} seconds.")

    def get_prediciton(self, num: Num) -> int:
        forward_results = self._forward(num)
        a2 = forward_results["a2"]
        pred = a2.index(max(a2))

        return pred

    def evaluate(self, n_samples: int = 500) -> float:
        correct = 0

        try:
            test_data = DataClass(n_samples, 0).test_data
        except OSError:
            print(f"{ERROR:} Datasets not found!")
            print("try: make extract")
            return None

        for i in trange(len(test_data), desc="evaluating"):
            num = test_data[i]
            forward_results = self._forward(num)
            a2 = forward_results["a2"]
            pred = a2.index(max(a2))
            if pred == num.label:
                correct += 1

        print(f"[EVALUATION]: {correct / len(test_data) * 100}%")
        return correct / len(test_data)
