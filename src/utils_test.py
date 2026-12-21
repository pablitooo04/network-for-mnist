def print_num(num) -> str:

    ramp = " .:-=+*#%@"

    mapping = {255/(len(ramp)-1)*i: c for i, c in enumerate(ramp)}
    result = ""

    for y in range(28):
        for x in range(28):
            for n, c in mapping.items():
                if num.data[y * 28 + x] <= n:
                    result += c
                    break

        result += "|\n"

    return result
