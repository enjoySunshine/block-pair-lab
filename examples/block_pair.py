import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def show(tag, left, right, kind):
    a = Tensor(left)
    b = Tensor(right)
    y = a.matmul(b) if kind == "mm" else a.reshape(1, 1) * b
    y.sum().backward()
    ys = " ".join(f"{float(v):.6f}" for v in y.flatten().tolist())
    gl = " ".join(f"{float(v):.6f}" for v in a.grad.flatten().tolist())
    gr = " ".join(f"{float(v):.6f}" for v in b.grad.flatten().tolist())
    print(tag, "y", ys, "gl", gl, "gr", gr, "dtype", y.dtype, "n", y.numel())

if __name__ == "__main__":
    left = [[1.0, 2.0], [3.0, 4.0]]
    right = [[5.0, 6.0], [7.0, 8.0]]
    show("ab", left, right, "mm")
    show("ba", right, left, "mm")
    show("tiny", [[2.0]], [[3.0, 4.0]], "mul")
