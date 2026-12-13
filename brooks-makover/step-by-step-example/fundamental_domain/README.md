# Fundamental domain of the worked example (n = 7, seed 12)

Supplementary figure `genus3_fundamental_domain.pdf` (Sec. 2.2 of the paper), computed exactly from the
side-pairing involution tau of Step 1. Requires numpy, scipy, matplotlib.

    python fundamental_domain.py   # ~5 s; writes genus3_fundamental_domain.pdf/.png and prints the checks
    python layout_search.py        # ~40 s; reproduces the choice of the spanning tree TREE

**(a) Poincare disk.** The 14 ideal triangles are developed along a spanning tree of the ribbon graph.
Zero shear makes each step a reflection in the shared side (`A_glue`). The result is an ideal 16-gon with
8 side pairings. The script asserts:

* the corner classes have sizes 24, 14, 4 (the phi-cycles of Step 2);
* every side pairing maps its side onto the partner side with reversed orientation;
* the 16 ideal vertices form 3 vertex cycles with (10, 5, 1) polygon vertices carrying (24, 14, 4) corners;
* all corners at one ideal point give the same canonical horoball (zero shear);
* the two side pairings across the double edges have trace 3 (length 2 arcosh(3/2) = 1.9248473).

Drawn: canonical horoballs (height >= 1), horocycles at y = 2, 4, 8, 16, truncation horocycles y = Y
(Y = 24.5325, 14.0132, 3.89619 from Sec. 3.1, h = 0.08), the 21 ideal edges and the two shortest
closed geodesics. The tree contains one edge of each double edge and minimises the hyperbolic radius of
the smallest disk containing the triangle centres; the domain is recentred at that disk's centre.

**(b) Cusp neighbourhoods to scale.** u = (x - k/2) exp(-t), t = log y. Since du dt = y^-2 dx dy, areas
are exact and the width at depth t is the horocycle length k exp(-t). Together the cusp neighbourhoods
have area 6n = 42, i.e. 3/pi of 14 pi; the core has area 14(pi - 3).
