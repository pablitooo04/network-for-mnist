import tkinter as tk
from neural_network import NeuralNetwork, Num


class GUI:
    def __init__(self, size: int, radius: float,
                 softness: float, network: NeuralNetwork) -> None:
        self.network = network
        self.cell_size = int(size / 28)

        self.grid = [[0.0 for _ in range(28)] for _ in range(28)]

        self.radius = radius
        self.softness = max(0.0, min(1.0, softness))

        self.root = tk.Tk()
        self.root.title("Test Your Digit")
        self.root.geometry(f"{size}x{size + 50}")

        self.canvas = tk.Canvas(
            self.root, width=size, height=size, bg="black")

        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<Button-1>", self.draw)
        self.canvas.bind("<Button-3>", self.reset)

        self.label = tk.Label(self.root, text="", font=("Courrier", 30))
        self.label.pack(pady=10)

        self.canvas.pack()

        self.root.mainloop()

    def draw(self, event, radius: float = 2.5, softness: float = 0.7):
        gx = int(event.x // self.cell_size)
        gy = int(event.y // self.cell_size)
        r_ceil = int(self.radius) + 1

        for dy in range(-r_ceil, r_ceil + 1):
            for dx in range(-r_ceil, r_ceil + 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < 28 and 0 <= ny < 28:
                    dist = (dx ** 2 + dy ** 2) ** 0.5
                    if dist <= self.radius:
                        if self.softness == 0.0:
                            val = 1.0
                        else:
                            t = dist / self.radius
                            inner = 1.0 - self.softness
                            if t <= inner:
                                val = 1.0
                            else:
                                val = 1.0 - (t - inner) / self.softness

                        if val > self.grid[ny][nx]:
                            self.grid[ny][nx] = val
                            gray = int(val * 255)
                            color = f"#{gray:02x}{gray:02x}{gray:02x}"
                            x1, y1 = nx * self.cell_size, ny * self.cell_size
                            x2, y2 = x1 + self.cell_size, y1 + self.cell_size
                            self.canvas.create_rectangle(
                                x1, y1, x2, y2, fill=color, outline="")

        self.test_one_digit()

    def reset(self, event=None):
        self.canvas.delete("all")
        for y in range(28):
            for x in range(28):
                self.grid[y][x] = 0.0

    def get_input_vector(self) -> list[float]:
        return [
            self.grid[y][x] for y in range(28)
            for x in range(28)
        ]

    def test_one_digit(self) -> None:
        flat_255 = [int(v * 255) for v in self.get_input_vector()]

        num = Num(["-1"] + flat_255)
        prediction = self.network.get_prediciton(num)

        self.label.config(text=f"DETECTED: {prediction}")
