import shlex
import argparse
import readline # Noqa
import random

from neural_network import NeuralNetwork, DataClass
from gui import GUI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="", exit_on_error=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train")
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--n_samples", type=int, default=2500)
    p_train.add_argument("--lr", type=float, default=0.01)

    p_eval = subparsers.add_parser("evaluate")
    p_eval.add_argument("--n_sample", type=int, default=10000)

    p_display = subparsers.add_parser("display")
    p_display.add_argument("--size", type=int, default=1000)
    p_display.add_argument("--radius", type=float, default=2.0)
    p_display.add_argument("--softness", type=float, default=0.7)

    p_print = subparsers.add_parser("print")
    p_print.add_argument("-n", type=int, default=random.randint(0, 9))

    subparsers.add_parser("exit")
    subparsers.add_parser("quit")

    return parser


def print_dataset(n: int) -> None:
    print("test")

    try:
        dataset = DataClass(100, 0)
    except OSError:
        print("Error: Datasets not found!")
        print("try: make extract")
        return None

    for num in dataset.test_data:
        if num.label == n:
            print(num)
            return None


def cli() -> None:
    parser = build_parser()

    while True:
        try:
            raw = input(">>> ").strip()
            if not raw:
                continue

            tokens = shlex.split(raw)
            args = parser.parse_args(tokens)

            match args.command:
                case "train":
                    network.train(args.epochs, args.n_samples, args.lr)
                case "evaluate":
                    network.evaluate(args.n_sample)
                case "display":
                    GUI(args.size, args.radius, args.softness, network)
                case "print":
                    print_dataset(args.n)
                case "exit" | "quit":
                    break

        except (argparse.ArgumentError, SystemExit) as e:
            print(f"Erreur de commande : {e}")
        except ValueError as e:
            print(f"Erreur de syntaxe : {e}")
        except (KeyboardInterrupt, EOFError):
            print()
            break


if __name__ == "__main__":
    network = NeuralNetwork()

    cli()
