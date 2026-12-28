"""The numbers of the README that are not part of the proof."""

import numpy as np

from galerkin import lowest
from inverse import EVEN, FIRST, LONG, SHORT, chart, crease, twin

BODY = np.array([1, 1.3, 1.69])


def report(axes, degree):
    lam, _, odd = lowest(axes, 8, degree)
    print("  " + "".join(f"{x:11.6f}" for x in lam))
    print("  " + "".join(f"{''.join(map(str, o)):>11}" for o in odd))


if __name__ == "__main__":
    other = twin(BODY)
    for name, axes in (("body", BODY), ("twin", other)):
        print(name, *(f"{s:.10f}" for s in axes),
              f"  volume {4 / 3 * np.pi * np.prod(axes):.4f}")
        report(axes, 26)
    print("largest change from degree 26 to 36:",
          f"{max(np.abs(lowest(x, 8, 26)[0] - lowest(x, 8, 36)[0]).max() for x in (BODY, other)):.0e}")
    print("twin of the twin", *(f"{s:.10f}" for s in twin(other)))

    print("\nthe crease: (1, b, c) with level 4 = level 5")
    print("    b        c      level 4   level 6   "
          "determinants       twins from c   last twin")
    for b in (1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
        C = crease(b)
        lam = lowest(C, 6, 26)[0]
        det = [np.linalg.det(chart(C, (FIRST, LONG, w))[1])
               for w in (SHORT, EVEN)]
        low, high = b, C[2] - 1e-3
        for _ in range(16):
            c = (low + high) / 2
            low, high = ((low, c) if twin((1, b, c), 20) is not None
                         else (c, high))
        last = twin((1, b, high), 20)
        print(f"{b:6.2f}{C[2]:10.5f}{lam[3]:10.4f}{lam[5]:10.4f}"
              f"{det[0]:10.4f}{det[1]:+9.4f}{high:14.4f}    "
              + " ".join(f"{s:.4f}" for s in last), flush=True)
