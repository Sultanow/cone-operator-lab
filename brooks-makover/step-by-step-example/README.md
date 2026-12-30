# Hearing the Graph?

**A pencil-and-paper walk through one genus-3 Brooks–Makover surface** — the readable, clickable version of the paper [`doc/main.pdf`](doc/main.pdf) (Eldar Sultanow, December 2026).

One small example, all the way round: from a ribbon graph to a cusped hyperbolic surface, from there to a compact genus-3 surface, and back from the spectrum to geometry and combinatorics.

```math
\boxed{\text{ribbon graph}}\to\boxed{\text{cusped surface }S}\to\boxed{\mathrm{Spec}(S)}
\qquad
\boxed{\text{compactification }\overline S}\to\boxed{\mathrm{Spec}(\overline S)}\to\boxed{\text{inverse information}}
```

![Genus-3 surface with three handles and three cusps](vis3d/cusp_funnels/genus3_cusp_funnels.png)

*The worked example, built directly from the ribbon data: a sphere with three handles and three cusps of combinatorial length 24 (blue), 14 (orange) and 4 (green). Combinatorics and topology are exact, the Euclidean shape is illustrative.* Code: [`run_all.py`](vis3d/cusp_funnels/run_all.py); `python run_all.py --from 4` redraws the picture in about 15 seconds. The same surface [path traced in Java 28](java28/README.md): [`Studio.java`](java28/src/Studio.java).

## Results at a glance

| Question | Answer | Where |
|---|---|---|
| What does the graph determine? | 14 triangles, 21 edges, 3 cusps (24, 14, 4), hence genus 3 exactly | [Step 2](#step-2-from-the-ribbon-graph-to-a-genus-3-surface) |
| Lowest positive eigenvalue of the cusped surface $S$ | $\lambda_1(S)\approx0.232<1/4$ | [Step 3](#step-3-the-cusped-spectral-problem) |
| … and of the compactification $\overline S$ | $\lambda_1(\overline S)\approx0.468$; compactification is not isospectral | [Step 5](#step-5-the-spectrum-after-compactification) |
| Can the genus be heard? | Yes: the Weyl slope gives $g$ within 0.015 of 3 for every cutoff $N\ge50$ | [6.1](#61-hear-the-genus) |
| Is $b_1=2g$ confirmed independently? | Yes: cellular and finite-element Hodge Laplacians both give $b_1=6$ | [6.1b](#61b-hodge-laplacian-an-exact-topological-cross-check) |
| Can the two shortest loops be heard? | Yes: 2.034 on the finest mesh, 1.997 extrapolated, truth 2 | [6.3](#63-hear-the-two-cycles-a-relative-selberg-filter) |
| Can the graph be heard in general? | No: an explicit Sunada pair with $n=14$ | [6.4](#64-what-cannot-be-heard-the-ribbon-graph-itself) |
| How many loop counts do the dual filters recover? | All up to trace 10 (length ≤ 4.58) from certified spectra up to $r=100$ | [6.7](#67-certified-spectra-up-to-r--100) |
| **Can *this* graph be heard?** | **Yes, numerically:** a Gaussian window on the same spectra gives every count up to trace 18, and of the 44,105 graphs with the same cusps only this one and its mirror image fit | [6.8](#68-gaussian-echoes-single-out-the-graph) |
| **And the other graphs with these cusps?** | **Always, exactly:** the loop counts up to trace 61 determine each of the 44,105 graphs up to mirror image, so within this class equal truncated Dirichlet spectra mean isometric surfaces | [6.8](#68-gaussian-echoes-single-out-the-graph) |

**Numerical status.** Combinatorial identities are exact. Spectral and uniformization results are numerical. The values in Steps 3–5 and 6.1 are the native JSON output of the archived v0.4.5 package with Shewchuk's `triangle` mesher for $(n,\mathrm{seed})=(7,12)$, $L_0=1$, $`T_{\rm ext}=5`$, $W=8$, $h=0.12, 0.10, 0.08, 0.06$. They replace an earlier pilot with a Delaunay fallback for the central polygons; the two differ from the fifth significant digit on. The relative Dirichlet experiment (6.3) and the certified spectra (6.7) use separate sets of spectra.

## Contents

1. [The ribbon graph](#step-1-the-ribbon-graph)
2. [From the ribbon graph to a genus-3 surface](#step-2-from-the-ribbon-graph-to-a-genus-3-surface)
3. [The cusped spectral problem](#step-3-the-cusped-spectral-problem)
4. [Compactification](#step-4-compactification)
5. [The spectrum after compactification](#step-5-the-spectrum-after-compactification)
6. [What can we hear back?](#step-6-what-can-we-hear-back)
7. [Reproduce it](#reproduce-it) · [Code and data](#code-and-data) · [Take-away](#take-away) · [References](#references)

---

## Step 1: the ribbon graph

The Brooks–Makover construction [[1]](#references) glues $2n$ ideal triangles. The configuration model pairs $6n$ darts uniformly (loops and multiple edges allowed); we condition on connectivity and require $g\ge2$. We take $n=7$: 14 trivalent vertices and $`E_G=3\cdot14/2=21`$ edges.

Label a dart by $d=3v+s$ with vertex $`v\in\{0,\dots,13\}`$ and position $`s\in\{0,1,2\}`$ in the cyclic order. The ribbon rotation is

```math
\sigma(3v+s)=3v+(s+1\bmod 3),
```

and for seed 12 the side-pairing involution $\tau$ consists of 21 pairs:

```text
( 0,29) ( 1, 6) ( 2, 4) ( 3,17) ( 5,21) ( 7,15) ( 8,23)
( 9,14) (10,27) (11,33) (12,41) (13,39) (16,35) (18,32)
(19,30) (20,37) (22,36) (24,31) (25,38) (26,34) (28,40)
```

As a multigraph:

```text
(0,9) (0,2) (0,1) (1,5) (1,7) (2,5) (2,7) (3,4) (3,9) (3,11)
(4,13) (4,13) (5,11) (6,10) (6,10) (6,12) (7,12) (8,10) (8,12) (8,11) (9,13)
```

The repeated pairs (4,13) and (6,10) are double edges; they return as the two shortest geodesics in 6.2. The cyclic order at each vertex is part of the data: without it we have a graph, not a ribbon graph.

<p align="center"><img src="ribbon_graph.png" width="520" alt="Trivalent multigraph with the two double edges highlighted"></p>

## Step 2: from the ribbon graph to a genus-3 surface

Every vertex becomes an ideal hyperbolic triangle with vertices $0,1,\infty$ in the upper half-plane. Paired sides are glued by orientation-compatible isometries that match the distinguished midpoints (zero shear). So $F=14$ and $E=21$. The ideal vertices are the cycles of the face permutation $\varphi=\tau\circ\sigma$ (start at 0: $0\to1\to6$, and so on):

| Cusp length $k$ | Cycle of $\varphi$ |
|---:|---|
| 24 | (1, 4, 21, 36, 20, 32, 19, 37, 25, 34, 16, 3, 2, 29, 10, 33, 26, 31, 18, 30, 24, 38, 22, 8) |
| 14 | (0, 6, 15, 35, 11, 14, 41, 13, 9, 27, 40, 12, 39, 28) |
| 4 | (5, 17, 7, 23) |

These are the always-turn-left paths of Brooks and Makover, not arbitrary graph cycles. In general $`\sum_c k_c=6n`$ and $g=1+(n-V)/2$. Here $V=3$, and the genus follows twice:

```math
\chi(\overline S)=V-E+F=3-21+14=-4=2-2g,\qquad
\chi(S)=F-E=-7=2-2g-3\quad\Longrightarrow\quad g=3 .
```

**Area.** An ideal triangle has area $\pi$, so $`\mathrm{Area}(S)=14\pi=43.9823\ldots=-2\pi\chi(S)`$. The canonical horocycles $y=1$ cut each triangle into a compact centre and three corners $`\{0\le x\le1,\ y\ge1\}`$ of area $`\int_0^1\!\int_1^\infty y^{-2}\,dy\,dx=1`$. A cusp of length $k$ therefore carries area exactly $k$, the compact core has area $2n(\pi-3)$, and the cusps carry the fraction

```math
\frac{6n}{2\pi n}=\frac3\pi\approx95.5\,\%
```

of **every** Brooks–Makover surface. Here: $24+14+4=42$ out of $14\pi$; core $14(\pi-3)=1.98230\ldots$ A Euclidean picture with cusps at their true size would show little of the handles.

### 2.1 The 3D picture

The picture at the top is computed from $(\sigma,\tau)$; it is a visualization map, not an isometric embedding.

1. Subdivide each triangle into a 10×10 grid and glue by $\tau$. The program checks $F=14$, $E=21$, $V=3$, $\chi=-4$ and $-7$.
2. Remove a grid neighbourhood of each cusp and cut along three disjoint non-separating curves. Result: a sphere with nine holes (three cusp mouths, three pairs of handle feet).
3. Place it on the unit sphere by a Tutte embedding (Laplace equation of $L=D-A$), then minimize a symmetric Dirichlet energy without flips. In the reference metric a corner at a cusp of length $k$ has angle $2\pi/k$, so every cusp becomes a round disk.
4. Close the cuts with handle tubes, vertex by vertex, and attach one horn per cusp. The program checks $\chi=-7$ with three open ends, i.e. genus $(2-\chi-3)/2=3$.

The 21 black curves are the ideal edges. They cross a handle eight times in total and continue as meridians, exactly $k$ on a horn of length $k$. Rings mark the horocycles $y=2,4,8,16$ (length $k/y$); the red ring is the truncation $y=Y=k/L$, $L\approx1$, of 3.1. Radii are drawn $`\propto y^{-1/2}`$ instead of $`y^{-1}`$ for legibility. The mesh may contain small local folds near the largest mouth; they do not affect the topology.

### 2.2 The exact intrinsic picture

![Fundamental domain in the Poincaré disk and unrolled cusps](fundamental_domain/genus3_fundamental_domain.png)

Code: [`fundamental_domain.py`](fundamental_domain/fundamental_domain.py), a few seconds.

**(a)** Thirteen of the 21 edges form a spanning tree. Developed along it with zero shear, each new triangle is the mirror image of its neighbour, and the 14 triangles tile an ideal 16-gon whose eight side pairings generate the deck group. Among about 4,000 trees that contain one edge of each double edge, the one with the smallest enclosing hyperbolic disk is used. Checked before drawing: the 16 ideal vertices form three cycles with 10, 5 and 1 polygon vertices carrying 24, 14 and 4 corners; the horocycles are tangent at the edge midpoints; the side pairings $d$ and $e$ (one per double edge) have trace 3 and axis length $\ell_2$; the pairing $c$ is parabolic and fixes the vertex of the $k=4$ cusp.

**(b)** The three cusps unrolled with $t=\log y$, $`u=(x-k/2)e^{-t}`$. Since $`du\,dt=y^{-2}dx\,dy`$, areas are exact and the width at depth $t$ is the horocycle length $`ke^{-t}`$.

### 2.3 The cusps with their true metric

With $t=\log y$ and $\theta=2\pi x/k$ the metric of a cusp reads

```math
ds^2=dt^2+R(t)^2\,d\theta^2,\qquad R(t)=\frac{k\,e^{-t}}{2\pi}=\frac{k}{2\pi y}.
```

A surface of revolution needs $|R'|\le1$, and $R'=-R$, so $k/y\le2\pi$: a horocycle longer than $2\pi$ cannot be a round circle. This is why Beltrami's pseudosphere ends at a rim of circumference $2\pi$. The $k=4$ cusp can be a piece of the pseudosphere throughout; $k=14$ and $k=24$ cannot be surfaces of revolution below $y=14/2\pi\approx2.23$ and $y=24/2\pi\approx3.82$.

![The three cusp neighbourhoods as ruffled surfaces](vis3d/cusp_mesh_embedding/cusp_neighbourhoods_mesh_embedding.png)

Code: [`cusp_mesh_embedding.py`](vis3d/cusp_mesh_embedding/cusp_mesh_embedding.py), a few minutes.

The pictures come from the mesh embedding of Lander et al. [[4]](#references): hyperbolic edge lengths (about 0.1) are the rest lengths of springs with short-range repulsion, plus bend springs with exact targets against mesh-scale crumpling. Start: the pseudosphere where possible, a cone opening downwards beyond the $2\pi$ horocycle; mesh up to $y=4k$. For $y\le k$ edge lengths are off by 0.02–0.03 % rms (at most 0.14 %), the median angle between neighbouring triangles is about 6°. Ruffles start exactly at horocycle length $2\pi$ and grow with the length (panel d). The shape is a local minimum, not unique: from a flat start the $k=24$ frill curls up around the horn.

## Step 3: the cusped spectral problem

A finite-area cusped surface has absolutely continuous spectrum $[1/4,\infty)$ and discrete spectrum in $[0,\infty)$; below $1/4$ there are finitely many $L^2$ eigenvalues, embedded ones (cusp forms) may occur above. The natural question is: **is there a positive $L^2$ eigenvalue below $1/4$, and where?**

### 3.1 Truncating the cusp

In cusp coordinates $x\in\mathbb R/k\mathbb Z$, $y\ge1$, the horocycle at height $Y$ has length $`L(Y)=\int_0^k dx/Y=k/Y`$. The ideal cut is $Y=k/L_0$ with $L_0=1$; on the logarithmic mesh

```math
J=\max\bigl(0,\mathrm{round}(\log(k/L_0)/h)\bigr),\qquad Y=e^{Jh},\qquad L=k/Y .
```

Each removed tail has area $L$. For $h=0.08$:

| $k$ | 24 | 14 | 4 |
|---|---:|---:|---:|
| Height $Y$ | 24.5325 | 14.0132 | 3.89619 |
| Cut length $L$ | 0.97829 | 0.99906 | 1.02664 |

Exact area of the thick part: $14\pi-3.00399=40.97830$; finite elements give 41.00374 (relative error $`6.2\times10^{-4}`$).

### 3.2 The finite-element matrices

P1 Rayleigh–Ritz: $Ku=\lambda Mu$ with $`K_{ij}=\langle\nabla\phi_i,\nabla\phi_j\rangle`$, $`M_{ij}=\langle\phi_i,\phi_j\rangle`$. In two dimensions $`\sqrt g\,g^{ij}=\delta^{ij}`$ for a conformally flat metric, so $K$ is the Euclidean chart stiffness matrix and the density $`y^{-2}`$ enters only $M$ (six-point, degree-four quadrature). Exact Rayleigh–Ritz values are upper bounds; chart approximation and quadrature remove this guarantee.

### 3.3 The infinite cusp as a boundary operator

Three domains must be kept apart: the truncated core $S_Y$ (Neumann reference), an extended core with cusp strips up to $`Y'=Y\exp(h\,\mathrm{round}(T_{\rm ext}/h))`$, and the compactification. The transparent boundary condition sits at $Y'$. With $\lambda=s(1-s)$, $s=1/2+\nu$, $`\nu=\sqrt{1/4-\lambda}`$, the square-integrable continuations are

```math
q_0(y)=y^{1/2-\nu},\qquad q_m(y)=\sqrt y\,K_\nu(2\pi|m|y/k),\qquad
\partial_n v=T(\lambda)v,\quad T(\lambda)e^{2\pi i m x/k}=Y'\,\frac{q_m'(Y')}{q_m(Y')}\,e^{2\pi i m x/k}.
```

The zero-mode multiplier is $1/2-\nu$ and must not be discarded. The normal points from the retained core towards increasing $y$. Green's identity gives the nonlinear eigenproblem

```math
[K-D(\lambda)]v=\lambda Mv,\qquad D_{ij}(\lambda)=\int_{\partial S_{Y'}}\phi_i\,T(\lambda)\phi_j\,ds .
```

It is the same transmission principle as in Levitin–Strohmaier [[5]](#references), who use the exterior Neumann-to-Dirichlet operator, not the identical algorithm. v0.4.5 freezes $D$ at each trial $\lambda$, solves with ARPACK (`eigsh`, shift-invert), removes the constant-like mode and searches a root of $\mu_1(\lambda)-\lambda$.

**Result.** $\lambda_1(S)\approx0.2319<1/4$ at $h=0.06$; Richardson extrapolation in $h^2$ gives 0.23176 (all values in the table of Step 5). This is numerical evidence, not a certified enclosure, and no proof that no smaller positive eigenvalue was missed. All meshes share the nominal $L_0$ and $`T_{\rm ext}`$, so cutoff sensitivity has to be tested separately. Not finding a root does not exclude an eigenvalue.

## Step 4: compactification

Topologically, each puncture is filled by one point. Geometrically, the cusp metric must be replaced by the unique smooth hyperbolic metric in the new conformal class.

With $w=\exp(2\pi i z/k)$ the truncation horocycle of length $L$ becomes a circle of radius $`r_0=\exp(-2\pi/L)`$, here 0.00162, 0.00186 and 0.00220. Glue in small flat disks to get an auxiliary metric $g_0$ and look for $`\bar g=e^{2u}g_0`$ with curvature $-1$ (it exists by Koebe–Poincaré). This is the Liouville equation

```math
\Delta_{+,g_0}u+K_{g_0}+e^{2u}=0 .
```

Discretely, with lumped mass $m_i$ and an interface term on the cap boundaries $\Gamma_c$:

```math
c_i=-\int_{S_Y}\phi_i\,dA+\sum_c\Bigl(\frac{2\pi}{L_c}-1\Bigr)\int_{\Gamma_c}\phi_i\,ds,\qquad
R_i=(Ku)_i+c_i+m_ie^{2u_i},\qquad H=K+\mathrm{diag}(2m_ie^{2u_i}),
```

solved by Newton steps $H\delta=-R$ with backtracking.

| Check at $h=0.08$ | Computed | Exact |
|---|---:|---:|
| Newton residual | $`2.6\times10^{-14}`$ | 0 |
| Area of $\overline S$ | 25.15106 | $8\pi=25.13274$ (rel. $`7.3\times10^{-4}`$; $`3.5\times10^{-4}`$ at $h=0.06$) |
| Discrete curvature sum | $\chi\approx-4.00405$ | $-4$ |

The conformal correction is strongest near the caps. Its mean on the height-1 horocycles is $-0.137$ ($k=24$), $-0.139$ ($k=14$) and $-0.445$ ($k=4$): largest for the shortest cusp. That motivates, but does not establish, locality. The height-one mean is not the puncture density, which in the radial disk model is estimated at horocycle length $\ell$ by

```math
\hat c_0=\exp\bigl\{2\bigl[\langle u_h\rangle_\ell-\log(2\pi/\ell)+2\pi/\ell\bigr]\bigr\}
```

(the unit disk has reference density 4 at its centre; this is not a constraint on the fit). For ensembles: fit cusp-length and size effects before testing global graph covariates, and resample independent surfaces within size strata, not individual cusps. The result is a discrete uniformization, not a certified constant-curvature metric.

## Step 5: the spectrum after compactification

$\overline S$ has purely discrete spectrum. For $h=0.08$ it starts with

```text
0, 0.468076, 1.598792, 2.248244, 3.096088, 3.265842, 3.501788, 4.175249, 4.460972, 5.043621, ...
```

| $h$ | $\lambda_1(S)$ (exact cusp DtN) | $\lambda_1(\overline S)$ |
|---:|---:|---:|
| 0.12 | 0.2324632 | 0.469440 |
| 0.10 | 0.2322685 | 0.468805 |
| 0.08 | 0.2320711 | 0.468076 |
| 0.06 | 0.2319337 | 0.467614 |

![Refinement of both spectral problems](convergence.png)

Code: [`make_figures.py`](make_figures.py).

The two limits are not expected to agree: **compactification is not isospectral.** The right consistency questions are whether the topology stays genus 3 (yes), whether Gauss–Bonnet holds to mesh error (yes), whether the Liouville residual is small (yes, on all four meshes) and whether each problem converges on its own (yes, consistent with second order).

## Step 6: what can we hear back?

### 6.1 Hear the genus

For a closed hyperbolic surface $`\mathrm{Area}=4\pi(g-1)`$, so Weyl's law reads $N(\lambda)\sim(g-1)\lambda$. A least-squares fit $`j=a\lambda_j+b`$ to the first 24 positive eigenvalues at $h=0.08$ has slope 1.9455, hence $g\approx2.9455$, which rounds to **3**.

With 1000 eigenvalues the fit drifts on every single mesh ($h=0.05$: $g=3.00, 2.96, 2.93, 2.85$ for $N=50, 200, 400, 1000$, $\lambda_N\approx25$ to 542), because the P1 shift $`\lambda_h\approx\lambda(1+C\lambda h^2)`$ flattens the counting function. Extrapolating each eigenvalue in $h^2$ over $h=0.06, 0.05$ removes the drift: $g=3.013$ for $N=50$ and 2.985–2.998 for all $N$ from 100 to 1000. The genus enters only through $K\equiv-1$, which turns the slope $A/(4\pi)$ into $g-1$.

### 6.1a The heat trace

The trace formula with $`h(\rho)=e^{-t\rho^2}`$ gives, for $A=8\pi$,

```math
H(t)=\sum_{j\ge0}e^{-t\lambda_j}=\frac{A}{4\pi t}+\frac{\chi(\overline S)}6+O(t)
=\frac2t-\frac23+\frac{2t}{15}+O(t^2)+G(t),\qquad G(t)\sim e^{-\ell_{\rm sys}^2/(4t)} ,
```

(using $`\int_0^\infty x\,dx/(e^{2\pi x}+1)=1/48`$ and $`\int_0^\infty x^3dx/(e^{2\pi x}+1)=7/1920`$). The constant $c_0$ yields $g=1-3c_0$, a curvature/topology check rather than an area conversion. Three effects limit a finite P1 spectrum: the missing tail $`(a/t)e^{-t\lambda_N}`$, $a=A/4\pi$ (negligible for $N=400$, $`\lambda_{\max}\approx210`$, $t\ge0.05$); the P1 shift, which lowers $H$ by about $2aCh^2/t^2$ and requires $t\gtrsim1.7h$ to stay below half a genus step; and $G(t)$, visible from $t\approx0.3$.

Evaluated: $`D(t)=H_N(t)+(a/t)e^{-t\lambda_N}-a/t`$ and $`g_H=1-3(D-at/15)`$, with $N=400$ and the computed area:

| $t$ | $f=t\lambda_N$ | $g_H$, $h=0.05$ | Richardson 0.08/0.06 | Richardson 0.06/0.05 | area heard |
|---:|---:|---:|---:|---:|---:|
| 0.050 | 10.4 | 3.882 | 2.980 | 3.041 | 2.861 |
| 0.075 | 15.5 | 3.422 | 2.982 | 3.016 | 2.904 |
| 0.100 | 20.7 | 3.250 | 2.984 | 3.006 | 2.923 |
| 0.150 | 31.1 | 3.090 | 2.955 | 2.967 | 2.913 |
| 0.200 | 41.4 | 2.958 | 2.874 | 2.882 | 2.841 |
| 0.300 | 62.2 | 2.661 | 2.617 | 2.621 | 2.594 |

With $N=1000$ the extrapolated values change by less than $`10^{-6}`$ for $t\ge0.075$. For $0.05\le t\le0.10$ the extrapolated constant gives $g=3$ to within 0.041, that is $\chi/6$ to within 0.014. A single mesh is far off: **mesh error limits the estimator, not $N$.**

*Area heard* replaces the area by the Weyl slope $a_W=1.9975$ of the same spectrum and thus uses the scalar spectrum alone. It still rounds to 3, but 0.08–0.14 low for $t\le0.15$ (2.83–2.92 for $N=400$–1000, down to 2.71 for $N=200$), because the slope error enters divided by $t$. Fitting $a$ together with the constant is unstable: over three windows, two models and $N=200$–1000, $g$ ranges from 1.44 to 4.09 on single meshes and from 3.35 to 4.09 after extrapolation, although the fitted $a$ stays within 2 % of 2. A blind heat-trace genus needs more accurate eigenvalues, not more of them. In general, report $`\hat c_0(N,h,t_{\min},t_{\max})`$ with its parameters, never just a rounded genus.

### 6.1b Hodge Laplacian: an exact topological cross-check

Hodge theory gives $`\dim\ker\Delta_1=b_1=2g=6`$. **Cellular check:** with $B_1$, $B_2$ the boundary matrices of the triangulation ($V=3$, $E=21$, $F=14$) and $`B_1B_2=0`$,

```math
L_1=B_1^TB_1+B_2B_2^T,\qquad
\dim\ker L_1=E-\mathrm{rank}\,B_1-\mathrm{rank}\,B_2=21-2-13=6 .
```

Non-harmonic one-forms split into exact and coexact parts, each a copy of the scalar spectrum: $`\mathrm{Spec}\,\Delta_1=\{0^{(6)},0.468^{(2)},1.599^{(2)},2.248^{(2)},\dots\}`$. With $`S(t)=\sum_{j\ge1}e^{-t\lambda_j}`$ this gives $`H_0-H_1+H_2=(1+S)-(6+2S)+(1+S)=-4=\chi(\overline S)`$ for every $t$.

**Finite-element check:** P1 zero-forms, Whitney one-forms and piecewise-constant two-forms in the mixed formulation [[9]](#references). The $L^2$ product of one-forms is conformally invariant, so the metric enters only the zero- and two-form masses. On all four meshes ($h=0.10$ to 0.05, up to 17,786 vertices and 53,370 edges): $V-E+F=-4$ and exactly six zero eigenvalues. The exact eigenvalues equal the scalar P1 values to $`10^{-11}`$. The coexact ones are a second, independent discretization that converges from below while P1 converges from above; for the first 25 eigenvalues the two extrapolations agree to $`(4\text{–}11)\times10^{-5}`$ ($\lambda_1=0.466979$ versus 0.466958), each between the two values at $h=0.05$. This validates the implementation; it is not blind recovery of the genus, because the incidence matrices already encode the topology.

### 6.1c Beyond hyperbolic surfaces

The rule $g=1+A/(4\pi)$ needs curvature $-1$. On a piecewise-flat surface with cone angles $\alpha_v$ (Friedrichs Laplacian)

```math
H_{\rm poly}(t)=\frac{A_{\rm poly}}{4\pi t}+\sum_v\frac{4\pi^2-\alpha_v^2}{24\pi\alpha_v}+o(1),
```

and the constant is not a function of $`\sum_v(2\pi-\alpha_v)=2\pi\chi`$ alone. **Worked example:** glue the same 14 triangles as equilateral Euclidean triangles of side 1. The cone angles are $k\pi/3$, i.e. $8\pi$, $14\pi/3$, $4\pi/3$; Gauss–Bonnet holds, $`-6\pi-\tfrac83\pi+\tfrac23\pi=-8\pi`$; but

```math
c_0^{\rm poly}=-\frac5{16}-\frac{10}{63}+\frac5{72}=-\frac{45}{112}\approx-0.402\ne-\frac23 .
```

The rule $g=1-3c_0$ would return $247/112\approx2.21$ and round to the wrong genus 2; the Weyl coefficient $14\sqrt3/(16\pi)\approx0.482$ no longer encodes the genus at all. A controlled next test is Mizhaev's genus-3 octahedron (24 vertices, 36 edges, eight nonagons) [[10]](#references): triangulate intrinsically, compute converged eigenvalues, compare with the cone-angle prediction. No polyhedral spectral values are claimed here.

### 6.1d What would count as a blind reconstruction?

Known genus, Euler characteristic, permutation and area may score a prediction but must not enter the estimator. One surface is an example, not an accuracy result. A benchmark should use independent random surfaces at several genera (and nonhyperbolic metrics for $g=0,1$), hold out entire surfaces, and report raw estimates, integer error rates, sensitivity to $N$, discretization and tail diagnostics, and area-only baselines.

| Estimator | Input besides the eigenvalues | Result |
|---|---|---|
| Weyl slope, 24 eigenvalues, $h=0.08$ | $K\equiv-1$ | $g\approx2.95$ |
| Weyl slope, $N=100$–1000, extrapolated | $K\equiv-1$ | $g=2.985$–2.998 |
| Heat constant, area supplied, extrapolated | area, smooth metric | $g=2.98$–3.04 |
| Heat constant, area from the Weyl slope | smooth metric | $g=2.83$–2.92 |
| Heat constant, area fitted | none | $g\in[1.44, 4.09]$, unstable |
| Cellular Hodge nullity | cell incidences, no eigenvalues | $b_1=6$ exactly |
| FEM Hodge Laplacian, four meshes | cell incidences, metric | $b_1=6$; coexact = scalar to $`10^{-4}`$ |
| Heat constant, equilateral metric | none | $g\approx2.21$, **wrong** |

### 6.2 From ribbon cycles to geodesics: the exact forward check

By Huber's theorem the Laplace spectrum of a closed hyperbolic surface determines the length spectrum and vice versa. On the original cusped surface $S$ (not automatically on $\overline S$) lengths are pure combinatorics. Entering a triangle through dart $a$, leave through $\sigma(a)$ (turn $L$) or $`\sigma^{-1}(a)`$ (turn $R$); then

```math
L=\begin{pmatrix}1&1\\0&1\end{pmatrix},\qquad R=\begin{pmatrix}1&0\\1&1\end{pmatrix},\qquad
\ell_S(w)=2\,\mathrm{arcosh}\frac{\mathrm{tr}\,M_w}{2}.
```

Constant words have trace 2 and are cusps. Primitive closed non-backtracking dart walks modulo rotation and reversal (which swaps $L$ and $R$) are the primitive closed geodesics. Primitivity refers to the walk, not to its letters, and distinct walks with equal trace keep their multiplicity. For the two double edges:

| Graph vertices | Exit darts | Entry darts | Turns | Trace |
|---|---|---|---|---:|
| (4, 13) | (12, 39) | (41, 13) | $LR$ | 3 |
| (6, 10) | (18, 30) | (32, 19) | $LR$ | 3 |

for instance $12\to41\to39\to13\to12$ under $`\tau,\sigma,\tau,\sigma^{-1}`$. Hence $`LR=\begin{pmatrix}2&1\\1&1\end{pmatrix}`$ and $`\ell_2=2\,\mathrm{arcosh}(3/2)=1.9248473002\ldots`$ A mixed word of length $q$ has trace at least $q+1$, so trace 3 occurs only for words of length two. For this loop-free graph the multiplicity at $\ell_2$ is exactly the number of mixed-turn double-edge cycles, $`C_2^{\rm hyp}=2`$ (in general different from the number $C_2$ of all simple two-edge cycles, since some can be parabolic).

Enumeration with $W=8$ (complete for $`\ell<2\,\mathrm{arcosh}((W+1)/2)=4.36928758\ldots`$):

| Cycle length | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|
| Simple cycles (unoriented) | 2 | 7 | 4 | 14 |
| Primitive walks revisiting a vertex | 0 | 0 | 4 | 9 |

| Trace | $\ell_S$ | Multiplicity |
|---:|---:|---:|
| 3 | 1.924847 | 2 |
| 5 | 3.133598 | 3 |
| 6 | 3.525494 | 1 |
| 7 | 3.849695 | 3 |

Nine primitive unoriented geodesics below the cutoff. (The count of nonsimple walks is a graph-level tangle proxy, not the Weil–Petersson notion.)

### 6.3 Hear the two cycles: a relative Selberg filter

Write $`\ell(m)=2\,\mathrm{arcosh}(m/2)`$ for integer trace $m\ge3$; the next possible length is $\ell(4)=2.6339157938\ldots$ With $`r_j=\sqrt{\lambda_j-1/4}`$ and $g_h$ the Fourier transform of the test function $h_f$, the hyperbolic side of the trace formula, over primitive unoriented geodesics, is

```math
H_X(h_f)=\sum_{\gamma\ \rm prim.}\sum_{q\ge1}\frac{\ell_\gamma\,g_h(q\ell_\gamma)}{\sinh(q\ell_\gamma/2)}.\qquad\text{(1)}
```

For cusped surfaces the formula also contains cusp terms, the scattering determinant and a threshold term, so discrete eigenvalues alone cannot be inserted. **Trick:** compare with a reference surface $R$ of equal area and matched cusp collars, both truncated at corresponding horocycles with Dirichlet conditions. If $g_h$ is supported in $[-T,T]$ and the collars extend inward from the cut to a depth $\delta>T$, finite propagation speed makes identity, parabolic, boundary and tail terms cancel:

```math
D_{h_f}:=\sum_jh_f\Bigl(\sqrt{\lambda_j^{S,D}-\tfrac14}\Bigr)-\sum_jh_f\Bigl(\sqrt{\lambda_j^{R,D}-\tfrac14}\Bigr)=H_S(h_f)-H_R(h_f).\qquad\text{(2)}
```

**Why a depth of more than** $T$ **is enough.** Let $`A=\sqrt{\Delta-1/4}`$. From $`\cos(tA)=2\cos^2(tA/2)-1`$ and self-adjointness, for test functions $\phi,\psi$ near a point $x$,

```math
\langle\cos(tA)\phi,\psi\rangle=2\bigl\langle\cos(\tfrac t2A)\phi,\cos(\tfrac t2A)\psi\bigr\rangle-\langle\phi,\psi\rangle .
```

Both factors on the right live within distance $T/2$ of $x$, so the diagonal kernel at $x$ sees no farther than that: a wave that is back at $x$ by time $T$ has gone at most $T/2$ away. Points farther than $T/2$ from the cut do not see it and behave as on the complete surface. Points closer than $\delta-T/2$ to the cut see only the collar, where $S$ and $R$ agree, and cancel. For $\delta>T$ every point is of at least one kind.

This is a locality-based derivation, first for smooth compactly supported tests, then by approximation; the full-spectrum identity still merits independent mathematical review.

**Isolate trace 3.** Convolve the indicator of $[-a,a]$ with $p\ge4$ normalized indicators of $[-b/p,b/p]$:

```math
h_f(r)=2a\,\mathrm{sinc}(ar)\,\mathrm{sinc}^p(br/p),\qquad \mathrm{supp}\,g_h=[-a-b,a+b].\qquad\text{(3)}
```

With $\ell(3)\lt T=a+b\lt\ell(4)$ only trace-3 geodesics survive ($2\ell(3)>T$ as well), and

```math
D_{h_f}=\bigl(C_2^{\rm hyp}(S)-C_2^{\rm hyp}(R)\bigr)\,w,\qquad w=\frac{\ell(3)\,g_h(\ell(3))}{\sinh(\ell(3)/2)}.\qquad\text{(4)}
```

$(a,b,p)=(1.8,0.75,4)$ gives $T=2.55$ and $w=0.4972325992250564$, without fitting any count. Eigenvalues below $1/4$ enter through imaginary $r_j$.

**Result.** Reference seed 5946 has $`C_2^{\rm hyp}=0`$; seeds 12, 457, 10504 share its area $14\pi$, genus 3 and cusp widths (4, 14, 24). Twelve spectra, 22,000 eigenvalues, production mesher on a Slurm cluster:

| Seed | $h$ | $`T_{\rm ext}`$ | Modes | Raw estimate | $`r_{\max}=12`$ | True |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0.08 | 5.5 | 1000 | 2.146386 | 2.145633 | 2 |
| 12 | 0.06 | 5.5 | 2000 | 2.078305 | 2.077310 | 2 |
| 12 | 0.06 | 7.0 | 2000 | 2.078312 | 2.077296 | 2 |
| 12 | 0.04 | 5.5 | 3000 | **2.034185** | 2.035844 | 2 |
| 457 | 0.08 | 5.5 | 1000 | 1.073092 | 1.070066 | 1 |
| 457 | 0.06 | 5.5 | 2000 | 1.039196 | 1.041212 | 1 |
| 10504 | 0.08 | 5.5 | 1000 | 0.000099 | −0.003730 | 0 |
| 10504 | 0.06 | 5.5 | 2000 | −0.000898 | −0.000135 | 0 |

The column *Raw estimate* uses the smaller spectral endpoint of the pair as cutoff, the column $`r_{\max}=12`$ a fixed one. All eight round correctly (they share one reference, so they are not eight independent samples). Largest relative eigenpair residual: $`8.24\times10^{-9}`$ at standard depth, $`1.66\times10^{-7}`$ at depth 7; residuals do not bound the discretization error.

![Mesh refinement of the relative decoder](doc/figures/relative_decoder_convergence.png)

Code: [`make_figures.py`](make_figures.py).

The unconstrained fit $`\hat C_2(h)=1.997441+22.971021\,h^2`$ and the two-mesh Richardson value 2.002671 do not impose the truth. Increasing $`T_{\rm ext}`$ from 5.5 to 7 changes the raw estimate by $`7.71\times10^{-6}`$ ($`1.36\times10^{-5}`$ at fixed cutoff). Alternative filters $(1.85,0.65,4)$, $(1.90,0.65,6)$, $(1.65,0.90,4)$, $(1.80,0.75,8)$ give 2.046610, 2.068291, 2.025865, 2.084755. The earlier fallback-mesh pilot gave 2.328267, 2.234021, 2.186988 at $h=0.12, 0.10, 0.08$ and was less stable (one alternative filter rounded to three on the coarsest mesh). Parabolic two-edge cycles are invisible to the filter.

**Five lengths at once.** For a bank of filters with support below $\ell(8)$,

```math
D_i=\sum_{m=3}^7B_{im}\bigl(c_m(S)-c_m(R)\bigr),\qquad B_{im}=\sum_{q\ell(m)\le T_i}\frac{\ell(m)\,g_i(q\ell(m))}{\sinh(q\ell(m)/2)} .
```

Since $2\ell(3)=\ell(7)$, the trace-7 column needs the repeated trace-3 contribution. Reference vector: (0, 0, 0, 5, 1). 60 values $T_i\in[2.2,4.1]$, $p=4$, $`a_i=T_i-b`$, least squares; $`T_{\rm ext}=7`$, $h=0.06, 0.04, 0.03$ with 2,000, 4,000, 5,000 eigenvalues (58,693 unknowns on the finest); collar depth $8.37>2T$. For $b=0.25$, $`r_{\max}=25`$:

| $h$ | $c_3$ | $c_4$ | $c_5$ | $c_6$ | $c_7$ |
|---:|---:|---:|---:|---:|---:|
| 0.06 | 1.97136 | 0.07213 | 2.82065 | 1.15795 | 5.93691 |
| 0.04 | 1.98601 | 0.03402 | 2.93904 | 0.95016 | 4.83681 |
| 0.03 | 1.99300 | 0.01754 | 2.96856 | 0.96726 | 3.92482 |
| True | 2 | 0 | 3 | 1 | 3 |

After mesh extrapolation, e.g. $b=0.35$, $`r_{\max}=20`$: (2.000705, −0.003991, 3.016413, 0.953587, 2.960999). All settings, failures included:

| $b$ | $`r_{\max}`$ | $c_7$, fit in $h^2$ | $c_7$, Richardson | Fit correct | Richardson correct |
|---:|---:|---:|---:|:---:|:---:|
| 0.25 | 12 | 3.342 | 2.646 | 5/5 | 5/5 |
| 0.25 | 20 | 3.319 | 3.635 | 5/5 | 4/5 |
| 0.25 | 25 | 3.472 | 2.752 | 5/5 | 5/5 |
| 0.35 | 12 | 5.470 | 3.259 | 4/5 | 5/5 |
| 0.35 | 20 | 3.128 | 2.961 | 5/5 | 5/5 |
| 0.35 | 25 | 2.805 | 3.065 | 5/5 | 5/5 |
| 0.50 | 12 | 8.278 | 5.755 | 4/5 | 4/5 |
| 0.50 | 20 | 2.271 | 2.668 | 4/5 | 5/5 |
| 0.50 | 25 | 2.271 | 2.698 | 4/5 | 5/5 |

Five of nine fits and seven of nine Richardson extrapolations are fully correct; $c_3$ to $c_6$ always are. Trace 7 stays sensitive to truncation and conditioning (condition numbers 28.29, 97.04, 537.12 for $b=0.25, 0.35, 0.50$). The settings share the same spectra and were explored on the same target: evidence, not a validated decoder.

### 6.4 What cannot be heard: the ribbon graph itself

Sunada's construction [[15]](#references) gives non-isometric isospectral covers from *almost conjugate* subgroups $`H_1,H_2\subset G`$: every conjugacy class of $G$ meets both in the same number of elements.

> **Proposition.** Let $S_0$ be a Brooks–Makover surface, $`\phi:\pi_1(S_0)\to G`$ a surjection onto a finite group and $`H_1,H_2\subset G`$ almost conjugate. Then the covers $S_i$ with $`\pi_1(S_i)=\phi^{-1}(H_i)`$ are Brooks–Makover surfaces with the same number of triangles, the same cusp widths and the same multiset of primitive cyclic turn words, hence the same trace multiplicities $c_m$ for every $m$.

*Proof.* The number of fixed points of $g$ on $G/H$ is $`|C_G(g)|\,\#([g]\cap H)/|H|`$, and $`|H_1|=|H_2|`$. So both permutation characters agree, and by Möbius inversion over powers $g$ has the same cycle type on $G/H_1$ and $G/H_2$. The triangulation lifts with zero shear. A cusp of width $k_0$ with image $g$ lifts to one cusp of width $jk_0$ per $j$-cycle; a primitive walk with word $w$ and image $g$ lifts to one primitive walk with word $w^j$ per $j$-cycle. ∎

The identity (2) sees only cusp data and trace multiplicities, so **no decoder of this type can separate $S_1$ from $S_2$.** With $G=GL(3,2)\cong PSL(2,7)$ acting on points and lines of the Fano plane, all 19,152 generating pairs over the two surfaces with $n=1$ give isomorphic or mirror-image pairs ($n=7$). Over a base with $n=2$ there is a genuine pair with $n=14$: genus 4, eight cusps of widths 20, 20, 10, 10, 10, 6, 6, 2, not isomorphic as ribbon graphs, mirror images or plain multigraphs, with equal trace multiplicities confirmed for all $m\le60$ (195 geodesics). Even simple-cycle counts differ (length-8 walks with mixed turns: 21 simple + 2 revisiting versus 22 + 1). Orientation is never audible: $`\sigma\mapsto\sigma^{-1}`$ gives an isometric mirror surface.

**Which cycles do the multiplicities count?** Words up to rotation and reversal:

| $m$ | words | $m$ | words |
|---:|---|---:|---|
| 3 | $LR$ | 7 | $(LR)^2$, $L^5R$ |
| 4 | $L^2R$ | 8 | $L^3R^2$, $L^6R$ |
| 5 | $L^3R$ | 9 | $L^7R$ |
| 6 | $L^2R^2$, $L^4R$ | 10 | $L^2RLR$, $L^4R^2$, $L^8R$ |

For $`m\in\{3,4,5,9\}`$ the word is unique: $c_3$ counts mixed-turn double edges, $c_4$ three-walks $L^2R$ (triangles with mixed turns), $c_5$ four-walks $L^3R$, $c_9$ eight-walks $L^7R$. The word $`L^{m-2}R`$ occurs for every $m$: it follows $m-2$ corners of one cusp and leaves it once.

**How many graphs share the data?** 40,000 random connected pairings with $n=7$, all $8\times10^8$ pairs compared, scaled by the roughly $`41!!/(14!\,3^{14})\approx3.1\times10^7`$ labeled pairings per relabeling class:

| Traces up to $M$ | 7 | 8 | 10 | 13 | 20 | ≥ 26 |
|---|---:|---:|---:|---:|---:|---:|
| Lengths up to $\ell(M)$ | 3.85 | 4.13 | 4.59 | 5.12 | 5.99 | 6.51 |
| Other graphs with equal data | 560 | 130 | 10 | 0.9 | 0.2 | none found (< 0.04) |

A typical $n=7$ graph is singled out, up to mirror image, from about trace 13. This describes typical surfaces and is not a theorem. For the cusps of our example, 6.8 replaces the sample by a complete enumeration and finds no exception.

### 6.5 Dual Selberg filters and an error budget

For a target trace $`m_*`$ construct an even $g$ (B-splines of degree 5) supported in $[-T,T]$ with

```math
K_m(g)=\sum_{q\ge1,\ q\ell(m)\le T}\frac{\ell(m)\,g(q\ell(m))}{\sinh(q\ell(m)/2)}=\delta_{mm_*}\quad\text{for all }m\text{ with }\ell(m)\le T .
```

Then $`D_{h_f}=c_{m_*}(S)-c_{m_*}(R)`$ exactly, whatever the other multiplicities are. The design uses only the lattice $\ell(m)$, no target data, and minimizes a predicted error with three parts:

1. **Common P1 shift** $`\lambda_h=\lambda(1+C\lambda h^2)`$. Its effect equals a chirped filter and is computable: predicted biases 0.105, 0.058, 0.025 at $h=0.08, 0.06, 0.04$ with $C=0.087$; observed 0.146, 0.078, 0.034 ($C=0.119$ matches all three; 6.7 measures $C\approx0.092$).
2. **Non-common eigenvalue errors**: assumed 20 % of the shift plus $`10^{-3}`$ in $r$. 6.7 measures at most 2.5 % above $r=15$ and no floor down to about $`10^{-5}`$.
3. **Cutoff at $`r_{\max}`$**: modelled by the observed $`N_S-N_R`$, rms 1.3, correlation length 0.15 up to $r=25$.

The dispersion correction $`\lambda=(\sqrt{1+4Ch^2\lambda_h}-1)/(2Ch^2)`$ costs nothing. One filter per trace, designed for $h=0.03$, $r\le25$, on the three deep pairs of 6.3:

| Trace | True | $h=0.06$ | 0.04 | 0.03 | Richardson corr. | Richardson raw | Pred. rms ($h=0.03$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 1.995 | 1.994 | 1.995 | 1.996 | 2.004 | 0.02 |
| 4 | 0 | −0.018 | −0.012 | −0.009 | −0.004 | 0.006 | 0.09 |
| 5 | 3 | 2.616 | 2.767 | 2.781 | 2.798 | 2.724 | 0.32 |
| 6 | 1 | 2.62 | 1.66 | 1.41 | 1.09 | 1.49 | 1.7 |
| 7 | 3 | −4.9 | 0.13 | 2.19 | 4.84 | 7.10 | 14 |

Traces 3–5 round correctly on every mesh, trace 6 from $h=0.03$ on, trace 7 fails as predicted; there the extrapolated bank of 6.3 does better. A-priori P1 requirements for a predicted rms of at most 0.15 on a single mesh:

| Trace | P1 (6.5) | P2 (6.6) |
|---|---|---|
| 4 | $h\le0.043$ at $`r_{\max}=25`$ | |
| 5 | $h\le0.017$ | $h\le0.11$ at $`r_{\max}=25`$ |
| 6 | $`r_{\max}\ge40`$, $h\le0.005$: $`2.7\times10^6`$ unknowns, 5,300 eigenpairs | $`r_{\max}\ge40`$, $h\le0.043$: $`1.8\times10^5`$ unknowns |
| ≥ 7 | not reachable for $h\ge0.003$, $`r_{\max}\le160`$ | depends on the error floor, see 6.7 |

Both error parts grow like $r^3h^2$, so refining a single P1 mesh does not help beyond trace 6.

### 6.6 Second-order elements

Isoparametric P2 elements for the truncated Dirichlet problem ([`p2/bmp2.py`](../bm_cusps/p2/bmp2.py)). Three details matter:

- **Fixed domain.** The P1 mesher rounds the cut, so the domain moves slightly with $h$. The P2 builder cuts exactly at $`Y_c=k_c/L_0`$ and puts the Dirichlet horocycle at $`Y_ce^{T_{\rm ext}}`$; only then do convergence orders and Richardson make sense.
- **Curved arcs.** Mid-edge nodes on the horocycle arcs of the central regions sit at the exact images; strips have straight edges in their chart.
- **Zero-angle corners.** The three height-1 horocycles are mutually tangent. At the 21 tangency points, and for about one sliver per triangle, chord midpoints are kept, because exactly curved elements degenerate there.

On the annulus $`\{x\in\mathbb R/\tfrac12\mathbb Z,\ 1\le y\le e^2\}`$ with exact lowest eigenvalues $\tfrac14+(n\pi/2)^2$ the P2 error falls by 15.9 and 16.0 per halving of $h$ (P1: 4). On the seed-12 domain ($`T_{\rm ext}=5.5`$, $\lambda\le420$, spectra complete by inertia), mean relative errors by eigenvalue index against P2 at $h=0.06$ (64,219 unknowns):

| Element | $h$ | Unknowns | 1–30 | 100–200 | 400–500 | 700–800 |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 0.08 | 9,801 | $`2.6\times10^{-3}`$ | $`2.3\times10^{-2}`$ | $`7.1\times10^{-2}`$ | $`1.2\times10^{-1}`$ |
| P1 | 0.04 | 33,215 | $`6.5\times10^{-4}`$ | $`5.7\times10^{-3}`$ | $`1.8\times10^{-2}`$ | $`2.9\times10^{-2}`$ |
| P2 | 0.16 | 13,147 | $`4.0\times10^{-4}`$ | $`1.3\times10^{-3}`$ | $`1.3\times10^{-2}`$ | $`3.3\times10^{-2}`$ |
| P2 | 0.12 | 20,571 | $`1.6\times10^{-4}`$ | $`3.2\times10^{-4}`$ | $`4.0\times10^{-3}`$ | $`1.1\times10^{-2}`$ |
| P2 | 0.08 | 39,267 | $`4.9\times10^{-5}`$ | $`3.7\times10^{-5}`$ | $`5.8\times10^{-4}`$ | $`1.7\times10^{-3}`$ |

High eigenvalues converge like $h^4$, the lowest slightly slower (chord geometry in the horns, below $`10^{-4}`$). The shift is $`\lambda_h\approx\lambda(1+C_2\lambda^2h^4)`$, $`C_2\approx1.2\times10^{-3}`$. At similar size P2 is about 17 times more accurate than P1 in the highest band.

Matched pair at $`T_{\rm ext}=7`$, all eigenvalues up to $\lambda=650$ at $h=0.12$ (22,755 unknowns, about 2,220 eigenvalues) and $h=0.08$ (42,459 unknowns, about 2,330), dual filters at $r\le25$, Richardson in $h^4$:

| Trace | True | Raw, $h=0.08$ | Raw, Richardson | Corr., $h=0.08$ | Corr., Richardson | Pred. rms |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 2.000 | 2.000 | 2.000 | 1.999 | 0.01 |
| 4 | 0 | −0.001 | −0.007 | 0.000 | −0.005 | 0.02 |
| 5 | 3 | 3.033 | 3.001 | 2.986 | 2.992 | 0.09 |
| 6 | 1 | 0.878 | 1.027 | 0.829 | 0.839 | 0.44 |
| 7 | 3 | 5.76 | 4.54 | 3.58 | 3.12 | 3.6 |

Traces 3–6 come out with fewer unknowns than the finest P1 meshes. For trace 7 the requirement hinged on the assumed error floor: with $`10^{-3}`$ in $r$ out of reach, with $`10^{-4}`$ about $`3.6\times10^5`$ unknowns and $`2\times10^4`$ eigenpairs. 6.7 measures the floor.

### 6.7 Certified spectra up to r = 100

Spectra of the matched pair (seed 12 against 5946, $`T_{\rm ext}=7`$) from [`inverse/slepc_spectrum.py`](../bm_cusps/inverse/slepc_spectrum.py): Krylov–Schur spectrum slicing in SLEPc [[18, 19]](#references) with MUMPS factorizations [[20]](#references), up to 64 MPI ranks, one subinterval of $`[-0.01,\lambda_{\max}]`$ each. **Certificate:** by Sylvester's law of inertia the number of negative pivots of an $LDL^T$ factorization of $K-\sigma M$ equals the number of eigenvalues below $\sigma$; a run counts only if the inertia difference equals the number of returned eigenvalues.

Two safeguards were necessary. A distributed MUMPS factorization on four ranks undercounted the inertia by 8–12 % at $\sigma\approx250$–320, so the certificate comes from a sequential one. Shifts almost on an eigenvalue made runs hang or crash until SLEPc's zero detection was on (one later crash went away when the subintervals moved). All 16 runs are certified, residuals below $`10^{-8}`$, 4–25 minutes on one node with at most 165 GB. The same counts confirm the 16 ARPACK spectra of 6.3 at 20 shifts each: nothing is missing.

**Calibration.** Reference: P2 Richardson over $h=0.06, 0.04$ up to $r\le40$. An independent P1 extrapolation ($h=0.03, 0.02$) agrees to $`1.5\times10^{-4}`$ up to $r=20$ and $`1.5\times10^{-3}`$ at $r=35$–40. Shift constants: $C=0.091$–0.095 for $r\ge10$ (mesh ratio 2.27–2.29, theory 2.25), $C_2=1.1$–$`1.5\times10^{-3}`$. Deviations from one smooth shift curve for both graphs (in $r$; *model* = 20 % of the shift + $`10^{-3}`$):

| $r$ | P1 $h=0.02$: shift | non-common | model | P2 $h=0.04$: shift | non-common | model |
|---|---:|---:|---:|---:|---:|---:|
| 10–15 | 0.039 | $`6.6\times10^{-4}`$ | $`8.8\times10^{-3}`$ | $`7\times10^{-4}`$ | $`3.2\times10^{-5}`$ | $`1.1\times10^{-3}`$ |
| 20–25 | 0.21 | $`1.9\times10^{-3}`$ | $`4.3\times10^{-2}`$ | 0.011 | $`2.1\times10^{-4}`$ | $`3.1\times10^{-3}`$ |
| 30–35 | 0.62 | $`3.1\times10^{-3}`$ | 0.13 | 0.055 | $`6.0\times10^{-4}`$ | $`1.2\times10^{-2}`$ |
| 35–40 | 0.90 | $`3.5\times10^{-3}`$ | 0.18 | 0.099 | $`7.7\times10^{-4}`$ | $`2.1\times10^{-2}`$ |

Above $r=15$ the non-common part is 0.3–2.5 % of the shift (below, up to 19 % for P2 at $r<10$, where both are tiny). No floor down to about $`10^{-5}`$. Caveat: the P2 reference uses the same two meshes and sees only errors that scale like $h^4$; the P1 comparison shows the same picture.

**Depth.** $`T_{\rm ext}=5.5, 7, 8.5`$ give the same estimate for every trace to three decimals, although the target eigenvalue below $1/4$ moves from 0.2433 via 0.2385 to 0.2359: congruent cusps cancel in (2).

**Filter support is the decisive parameter.** 6.5 placed $T$ at 30, 55 or 80 % of the gap $\ell(m+1)-\ell(m)$. The best of these gives trace 7 as 2.725 (predicted rms 0.163), an offset of −0.27 that changes neither with mesh nor cutoff ($`r_{\max}=25`$–40) nor depth. At 95 % it falls to −0.07 (predicted 0.031), at 98 % to −0.05 (0.022). The two values were added after this observation; the choice among them is blind, by smallest predicted rms. With measured parameters ($C=0.092$, $`C_2=1.3\times10^{-3}`$, 2 %, floor $`10^{-5}`$), $\lambda\le2550$, about 9,000 eigenvalues per surface, 235k and 331k unknowns:

| Trace | True | $h=0.03$ | $h=0.025$ | Richardson corr. | Richardson raw | Pred. rms ($h=0.025$) |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 2.000 | 2.000 | 2.000 | 2.000 | 0.000 |
| 4 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 5 | 3 | 3.000 | 3.000 | 3.000 | 3.000 | 0.000 |
| 6 | 1 | 1.002 | 1.001 | 1.001 | 1.001 | 0.001 |
| 7 | 3 | 2.996 | 2.998 | 2.999 | 2.999 | 0.003 |
| 8 | 0 | 0.028 | 0.015 | 0.002 | −0.001 | 0.033 |
| 9 | 2 | 1.657 | 1.822 | 1.975 | 2.001 | 0.29 |
| 10 | 3 | 7.05 | 4.46 | 2.05 | 2.21 | 4.2 |

All multiplicities up to trace 9 ($\ell\le4.369$) are recovered, trace 10 fails as predicted. At $r\le40$, $h=0.04$ the same filters recover traces 3–8 (trace 8: 0.26, predicted 0.23), where the model still underestimated the single-mesh errors of traces 6 and 7 by a factor of about 3. A single mesh does not bring trace 9 below a predicted 0.15 even at $h=0.02$, $`r_{\max}=80`$ (0.16). For trace 10 the cutoff alone contributes 1.58 at $r\le50$, but 0.07 at $r\le100$.

**Up to $r=100$:** all P2 eigenvalues up to $\lambda=10000.5$ at $h=0.02$ (502,931 unknowns, 34,623 eigenvalues on each surface) and $h=0.015$ (872,547 unknowns; 35,029 and 35,028 eigenvalues).

- *Crashes.* At $h=0.015$ single MUMPS factorizations crashed after about 15 minutes in two pilot runs and took all ranks down. [`slepc_trace10.sbatch`](../bm_cusps/inverse/slurm/slepc_trace10.sbatch) cuts the interval into four windows of 60 independent one-process slices (about 150 eigenvalues each), every slice certified at both ends and retried with other shifts if needed. [`merge_windows.py`](../bm_cusps/inverse/merge_windows.py) accepts the union only if neighbours agree on the inertia at their common end and the total matches. One window at $h=0.02$ computed both ways: 8,582 eigenvalues each, largest relative difference $`8.6\times10^{-12}`$.
- *A certified spectrum can still be wrong.* The first spectra at $h=0.015$ were certified complete and useless: the area bound was passed to Triangle as `a6.48e-05`, Triangle reads only digits and dots, took 6.48 and left the central regions almost unrefined. **Inertia certifies the discrete spectrum, not the mesh.** Only the comparison between meshes showed it (from index 1000 on, eigenvalues at $h=0.015$ above those at $h=0.02$, $C_2$ negative). [`bmsurf.py`](../bm_cusps/bmsurf.py) and [`p2/bmp2.py`](../bm_cusps/p2/bmp2.py) now write fixed-point bounds and check the median triangle area; every other mesh of this note is bit-identical.
- *Quality.* Residuals below $`3\times10^{-10}`$ ($h=0.02$) and $`2\times10^{-11}`$ ($h=0.015$), except in the lowest slices ($`7.9\times10^{-9}`$, $`5.3\times10^{-6}`$), which hold the eigenvalue near $`6\times10^{-5}`$ (SLEPc divides by the eigenvalue). 21–36 minutes per window, at most 251 GB. $`C_2=1.45\times10^{-3}`$ at $r=10$–20, $`1.50\times10^{-3}`$ at 20–30, $`1.15\times10^{-3}`$ at 90–100, equal on both surfaces to $`1.1\times10^{-6}`$. Non-common part 1.1 % of the shift at $r=40$–50, 0.3 % at 90–100.

Filters for $h=0.015$, $`r_{\max}=100`$, parameters fixed before the run (blind choice: 98 % of the gap for every trace):

| Trace | True | $h=0.02$ | $h=0.015$ | Richardson corr. | Richardson raw | Pred. rms ($h=0.015$) |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 2.000 | 2.000 | 2.000 | 2.000 | 0.000 |
| 4 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 5 | 3 | 3.000 | 3.000 | 3.000 | 3.000 | 0.000 |
| 6 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 7 | 3 | 2.999 | 2.999 | 3.000 | 2.999 | 0.001 |
| 8 | 0 | −0.001 | −0.001 | −0.001 | −0.001 | 0.006 |
| 9 | 2 | 2.052 | 2.019 | 2.004 | 2.026 | 0.074 |
| 10 | 3 | 2.926 | 2.985 | 3.013 | 2.814 | 1.0 |
| 11 | 7 | −40.1 | −12.1 | 0.87 | −2.95 | 30 |

**All primitive multiplicities up to trace 10 are recovered**, i.e. those of all closed geodesics of length at most $\ell(10)=4.585$; trace 11 fails, as predicted. At trace 10 the observed errors lie far below the predicted 1.03 (of which 0.71 is the common shift, removed by the correction, 0.07 the cutoff, 0.74 the non-common part modelled at 2 % where 0.3–0.4 % was measured). One correct rounding at trace 10 is evidence, not a guarantee.

The supports reach $T=4.58$ at trace 9 and $T=4.95$ at trace 11. Both lie below the smallest collar depth $`\log4+T_{\rm ext}`$ (8.39 for $`T_{\rm ext}=7`$, 6.89 for 5.5), as (2) requires. That these filters stop at trace 10 is a limit of the filters, not of the spectra: see 6.8.

### 6.8 Gaussian echoes single out the graph

*Code: [`gaussian_echo.py`](../bm_cusps/inverse/limits/gaussian_echo.py) for every number of this section, and independently in Java 28: [`java28/`](java28).*

The dual filters stop at trace 10 because of how they are designed. The design avoids large $r$, where the assumed eigenvalue errors are largest. To separate neighbouring lengths without high frequencies it needs large weights that nearly cancel: up to 731 at trace 10 and $`2.1\times10^4`$ at trace 11. That amplifies small errors. A Gaussian window also uses the high frequencies, and its weights stay below 0.2. For a time $t$ and a blur $\varepsilon$ take

```math
h_t(r)=\cos(rt)\,e^{-\varepsilon^2r^2/2},\qquad
E(t)=\frac{2\varepsilon\sqrt{2\pi}\,\sinh(t/2)}{t}\Bigl[\sum_jh_t(r_j^S)-\sum_jh_t(r_j^R)\Bigr].
```

By (2), $E(t)$ is a sum of bells of width $\varepsilon$ at the lengths $`q\,\ell(m)`$, and the bell at $\ell(m)$ has height $`c_m(S)-c_m(R)`$ plus $1/q$ for every $q$-fold lap of a shorter loop (trace 7 is the second lap of trace 3, trace 18 its third, trace 14 the second of trace 4). With $\varepsilon=0.035$, the certified P2 spectra at $h=0.015$ (35,029 and 35,028 eigenvalues), **one mesh, no extrapolation, no shift correction**, and the known counts of the reference added back:

| Trace | $\ell(m)$ | Echo strength | Loops heard | True | Graphs left |
|---:|---:|---:|---:|---:|---:|
| – | | | | | 44,105 |
| 3 | 1.9248 | 2.000 | 2 | 2 | 3,929 |
| 4 | 2.6339 | 0.000 | 0 | 0 | 1,715 |
| 5 | 3.1336 | 2.994 | 3 | 3 | 116 |
| 6 | 3.5255 | 1.011 | 1 | 1 | 54 |
| 7 | 3.8497 | 3.000 | 3 | 3 | 10 |
| 8 | 4.1269 | 0.010 | 0 | 0 | 10 |
| 9 | 4.3693 | 1.996 | 2 | 2 | 10 |
| 10 | 4.5849 | 3.000 | 3 | 3 | 10 |
| 11 | 4.7791 | 6.973 | 7 | 7 | 6 |
| 12 | 4.9558 | 0.012 | 0 | 0 | 6 |
| 13 | 5.1180 | 4.981 | 5 | 5 | 4 |
| 14 | 5.2678 | 0.012 | 0 | 0 | 4 |
| 15 | 5.4072 | 2.004 | 2 | 2 | 4 |
| 16 | 5.5373 | 0.034 | 0 | 0 | 4 |
| 17 | 5.6595 | 4.016 | 4 | 4 | 4 |
| 18 | 5.7745 | 4.061 | 4 | 4 | **2** |

![Echogram and remaining graphs](java28/images/echogram.png)

Code: [`HearTheGraph.java`](java28/src/HearTheGraph.java); the same numbers in Python: [`gaussian_echo.py`](../bm_cusps/inverse/limits/gaussian_echo.py).

The heights are never off by more than 0.061. **The last column answers the title question for this graph.** There are 44,105 connected cubic ribbon graphs with 14 vertices and cusp widths (24, 14, 4), up to isomorphism, 97 of them with a symmetry of order two. Both programs enumerate them all by filling in $\tau$ for the fixed face permutation (Java: [`Detective.java`](java28/src/Detective.java)). Exactly two of them have the loop counts heard up to trace 18: the graph of Step 1 and its mirror image, which no spectrum can tell apart. The count was checked by sampling: 8,439 hits among $6\times10^6$ random pairings give a mass $`\sum1/|\mathrm{Aut}|`$ of $44{,}232\pm481$, against 44,056.5 enumerated.

The graph is not a lucky case. Share of the 44,105 graphs that are determined, up to mirror image, by their exact counts up to trace $M$:

| $M$ | 7 | 8 | 10 | 13 | 15 | 18 | 20 | 22 | 26 | 40 | 61 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Share | 1.1 % | 5.4 % | 40.8 % | 83.8 % | 91.5 % | **96.4 %** | 97.7 % | 98.7 % | 99.3 % | 99.8 % | **100 %** |

The last column is exact and needs no computed spectrum.

> **Proposition (all graphs of the class).** Let $G$ and $G'$ be connected cubic ribbon graphs with 14 vertices and cusp widths (24, 14, 4). If $`c_m(G)=c_m(G')`$ for $3\le m\le61$, then $G'$ is isomorphic to $G$ or to its mirror image. The bound 61 cannot be lowered.

*Proof.* Exhaustive computation in exact integer arithmetic. The 44,105 graphs form 22,307 classes up to mirror image. Compared up to trace 26, 40 and 60, there remain 296, 80 and 4 graphs that agree with a graph of another class. The last four are two graphs and their mirror images, with $`c_{61}=14`$ and $`c_{61}=13`$. Separate implementations in Python ([`gaussian_echo.py`](../bm_cusps/inverse/limits/gaussian_echo.py)) and Java ([`Census.java`](java28/src/Census.java), 5 seconds) give the same numbers. ∎

> **Corollary (one can hear the graph within the class).** Let $S$ and $S'$ be the surfaces of two such graphs, both truncated with $L_0=1$, $`T_{\rm ext}=7`$ and Dirichlet conditions at the cuts. If the truncated surfaces have the same spectrum, with multiplicities, then $S$ and $S'$ are isometric.

*Proof.* The surfaces have equal area and matched collars of depth at least $`\delta=\log4+7=8.386`$. Equal spectra make the left side of (2) vanish for the pair $S,S'$, so for every even smooth $g_h$ supported in $[-T,T]$ with $T\lt\delta$

```math
0=\sum_m\bigl(c_m(S)-c_m(S')\bigr)\sum_{q\ge1}\frac{\ell(m)\,g_h(q\ell(m))}{\sinh(q\ell(m)/2)}.
```

Suppose the counts differ at some trace $m$ with $\ell(m)\lt\delta$, and take the smallest one. Let $g_h$ be positive at $\pm\ell(m)$ and supported so close to these points that it meets no other length. Smaller traces have zero coefficients and larger ones have longer loops, so only the term $q=1$ of trace $m$ is left. It is not zero, a contradiction. Hence the counts agree whenever $\ell(m)\lt\delta$, that is for $m\le66$, and the proposition applies. Mirror images are isometric. ∎

The corollary needs no reference surface and no numerical spectrum, but it rests on (2). The collar condition $\delta>T$ of 6.3 is essential: with $\delta>2T$ the same argument would reach only trace 8.

**How far does it reach?** Reading single heights needs $\varepsilon$ small against the spacing of the lengths ($`\ell(19)-\ell(18)=0.11`$). A linear least-squares fit of all bells to the curve separates them better. Last trace up to which every count is right (heights read up to trace 24, fit up to trace 44, so these are the largest possible entries):

| Spectra | $\varepsilon$ | Heights read off | Least squares |
|---|---|---|---|
| $r\le100$, $h=0.015$ | 0.03, 0.035, 0.04, 0.05 | 24, 23, 22, 17 | 42, 41, 40, 37 |
| $r\le100$, $h=0.02$ | same | 24, 24, 23, 17 | 33, 32, 32, 36 |
| $r\le100$, Richardson over both | same | 24, 23, 22, 17 | 44, 44, 44, 44 |
| $r\le50$, $h=0.025$ | 0.05, 0.06, 0.07, 0.08 | 17, 15, 11, 11 | 27, 28, 34, 27 |
| $r\le50$, Richardson over $h=0.03, 0.025$ | same | 17, 15, 11, 11 | 28, 29, 30, 35 |

With least squares every setting gives all counts up to trace 18, and thus the graph. About 9,000 eigenvalues per surface ($r\le50$) are already enough.

**Controls.** The coarse P1 spectra of 6.3 ($h=0.06$, 2,000 eigenvalues, common shift removed, $\varepsilon=0.10$, least squares) offer two further targets:

| Seed | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Graphs left |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 457 | 1.00 | 0.00 | 0.00 | 2.03 | 1.98 | 2.01 | −0.03 | 2.09 | 4 |
| 10504 | 0.00 | 0.00 | 1.97 | 1.99 | 3.00 | 2.02 | 1.00 | 4.04 | **2** |
| 12 | 2.01 | 0.00 | 2.97 | 1.08 | 2.97 | −0.07 | 2.07 | 2.88 | 10 |

All 24 values round to the enumerated counts.

**What this does not show.** The readout from computed spectra is numerical evidence, not a proof. It needs a reference surface with known graph and the same cusps, and it was introduced after the dual filters had failed at trace 11 on the same pair. A test with a window fixed beforehand on further certified pairs is still missing. The proposition and the corollary are exact, but they cover a single class with known cusps, and the corollary assumes the complete exact spectrum. 6.4 remains in force: for $n=14$ there are pairs that no such decoder can separate. The Gaussian has no compact support, so (2) holds up to its tail beyond the collar, a factor below $`10^{-19}`$ for all times and blurs used here.

## Reproduce it

1. Verify the 21 dart pairings and the three cycles of $\tau\circ\sigma$.
2. Compute $F=14$, $E=21$, $V=3$, hence $\chi=-4$ and $g=3$.
3. Assemble P1 stiffness and mass matrices and reproduce the DtN value near 0.232.
4. Fill the three cusps, solve the Liouville equation, verify area ≈ $8\pi$.
5. Solve the compact eigenproblem and reproduce $\lambda_1\approx0.468$ with mesh convergence.
6. Fit $N(\lambda)$ and recover a slope near 2, hence genus 3; use the relative Dirichlet filter to recover the cycle count 2.

All commands run from `brooks-makover/bm_cusps`.

<details open><summary><b>Steps 3–5 and 6.1</b> (seconds each)</summary>

```bash
for H in 0.12 0.10 0.08 0.06; do
  python run_bm.py --n 7 --seed 12 --h $H --L0 1.0 --T-ext 5.0 --W 8 \
    --neig 40 --out results_native/genus3_n7_seed12_h${H}_neig40.json; done
(cd ../step-by-step-example && python make_figures.py)
```
</details>

<details><summary><b>6.1–6.1b: compact spectrum, heat trace, Hodge</b> (about ten minutes)</summary>

```bash
for H in 0.10 0.08 0.06 0.05; do
  python run_bm.py --n 7 --seed 12 --h $H --L0 1.0 --T-ext 5.0 --W 8 \
    --neig 1000 --out results_native/genus3_n7_seed12_h${H}_neig1000.json; done
python compact/hodge1.py --h 0.10 0.08 0.06 0.05 --out compact/hodge1.json
python compact/compact_validation.py
```
</details>

<details><summary><b>6.2: combinatorics without FEM</b></summary>

```python
import numpy as np
from bmsurf import BMSurface
from bmgraph import cycle_and_length_features
s = BMSurface.random(7, np.random.default_rng(12))
assert sorted(s.k) == [4, 14, 24] and s.g == 3
print(cycle_and_length_features(s, W=8))
```
</details>

<details><summary><b>6.3: relative decoder from the saved spectra</b></summary>

```bash
python inverse/test_decoder.py
python inverse/relative_decoder.py inverse/results/target_h008.json \
  inverse/results/reference_h008.json --reference-count 0
python inverse/evaluate_campaign.py --rmax 12
python inverse/evaluate_lengths.py --reference-counts 0 0 0 5 1 --rmax 25
```

Production runs: `inverse/slurm/relative.sbatch` with `pilot.tsv` and `lengths.tsv`; sixteen native JSON files in `inverse/cluster_results`.
</details>

<details><summary><b>6.4–6.6: limits, dual filters, P2</b> (no new eigenvalues for 6.4–6.5)</summary>

```bash
python inverse/limits/ribbon.py                    # enumerator, checked against 6.2
python inverse/limits/gassmann_pair.py             # explicit Sunada pair, n = 14
python inverse/limits/ambiguity_study.py 40000 50
python inverse/limits/chirp_model.py               # P1 bias model vs. trace-3 data
python inverse/limits/real_test_meshes.py          # dual filters on the deep pairs
python inverse/limits/requirements.py              # single-mesh P1 requirements
python inverse/limits/pencil_checks.py             # cellular Hodge, cone metric
python p2/test_annulus.py                          # exact cusp-annulus test
python p2/test_rates.py                            # P2 vs P1 by index (~20 min)
python p2/p2_spectrum.py --seed 12 --h 0.08 --T-ext 7 --lam-max 650 \
  --out p2/results/n7_s12_P2_h0.08_d7.0.json       # likewise seed 5946, h = 0.12
python p2/p2_decoder_test.py
python inverse/limits/requirements.py P2
```
</details>

<details><summary><b>6.7: certified spectra</b> (Slurm; merging and evaluation need no cluster)</summary>

```bash
sbatch --array=1-12 inverse/slurm/slepc_calibration.sbatch    # r <= 40
sbatch --array=1-4 inverse/slurm/slepc_trace8.sbatch          # r <= 50
# r <= 100: h = 0.015 (tasks 1-8), then h = 0.02 (tasks 9-16)
sbatch --array=1-8 --ntasks=48 --mem=370G inverse/slurm/slepc_trace10.sbatch
sbatch --array=9-16 --mem=340G inverse/slurm/slepc_trace10.sbatch
python inverse/merge_windows.py                               # joins and checks the slices
sbatch inverse/slurm/arpack_audit.sbatch                      # audit of the 6.3 spectra
python inverse/limits/slepc_eval.py                           # tables of 6.7 (~2 min)
```
</details>

<details><summary><b>6.8: echoes and graph search</b> (about 4 minutes in Python, seconds in Java 28)</summary>

```bash
python inverse/limits/gaussian_echo.py
(cd ../step-by-step-example/java28 && java @java28.args src/HearTheGraph.java)          # PowerShell: "@java28.args"
(cd ../step-by-step-example/java28 && java @java28.args src/HearTheGraph.java census)   # the proposition
```
</details>

Mesh embedding of 2.3 (NumPy, SciPy, Matplotlib, about five minutes): `python cusp_mesh_embedding.py` in [`vis3d/cusp_mesh_embedding`](vis3d/cusp_mesh_embedding).

Record the exact pairings, `(n, seed)`, code version or commit, dependencies, `h`, `L0`, `T_ext`, `W`, solver tolerances and output JSON. A cached graph scan must use the same feature version and counting convention.

**Historical checks, not rerun here:** a hyperbolic disk, right-angled hexagon closure, pair-of-pants and genus-3 area and zero modes, and the Bolza surface ($\lambda_1\approx3.83568$ versus 3.838887). The older archive (15 files, 14 distinct surfaces, one surface each at $n=64, 128$) is not an independent ensemble and is not used as evidence.

**Still open:** a benchmark across independently generated surfaces of different genus with the genus hidden until evaluation, and Mizhaev's polyhedron as an out-of-class test, not pooled with curvature −1 surfaces. For 6.8, a blind test on further certified pairs with window and blur fixed beforehand.

## Code and data

Spectra are JSON files with schema `bm-relative-dirichlet-v1`: mesh width, truncation depth, solver, residuals, hashes of the source files, and for SLEPc the inertia counts.

| Result | Code | Data and figures |
|---|---|---|
| Ribbon graph (Step 1) | [`make_figures.py`](make_figures.py) | [`ribbon_graph.png`](ribbon_graph.png) |
| 3D surface with cusps (2.1) | [`vis3d/cusp_funnels/run_all.py`](vis3d/cusp_funnels/run_all.py) | [`genus3_cusp_funnels.obj`](vis3d/cusp_funnels/genus3_cusp_funnels.obj), [`.stl`](vis3d/cusp_funnels/genus3_cusp_funnels.stl), [`.png`](vis3d/cusp_funnels/genus3_cusp_funnels.png) |
| Fundamental domain (2.2) | [`fundamental_domain/fundamental_domain.py`](fundamental_domain/fundamental_domain.py), [`layout_search.py`](fundamental_domain/layout_search.py) | [`genus3_fundamental_domain.pdf`](fundamental_domain/genus3_fundamental_domain.pdf) |
| Cusps with their metric (2.3) | [`vis3d/cusp_mesh_embedding/cusp_mesh_embedding.py`](vis3d/cusp_mesh_embedding/cusp_mesh_embedding.py) | [`cusp_k24.obj`](vis3d/cusp_mesh_embedding/cusp_k24.obj), [`cusp_k14.obj`](vis3d/cusp_mesh_embedding/cusp_k14.obj), [`cusp_k4.obj`](vis3d/cusp_mesh_embedding/cusp_k4.obj) |
| Cusped and compact spectra, refinement (Steps 3–5) | [`run_bm.py`](../bm_cusps/run_bm.py), [`bmsurf.py`](../bm_cusps/bmsurf.py), [`bmfem.py`](../bm_cusps/bmfem.py), [`make_figures.py`](make_figures.py) | [`results_native/`](../bm_cusps/results_native) (`…_h*_neig40.json`), [`convergence.png`](convergence.png) |
| Weyl slope, heat trace (6.1–6.1a) | [`compact/compact_validation.py`](../bm_cusps/compact/compact_validation.py) | [`results_native/`](../bm_cusps/results_native) (`…_h*_neig1000.json`), [`compact_weyl.csv`](../bm_cusps/compact/compact_weyl.csv), [`compact_heat.csv`](../bm_cusps/compact/compact_heat.csv), [`compact_heat_area_heard.csv`](../bm_cusps/compact/compact_heat_area_heard.csv), [`compact_heat_blind.csv`](../bm_cusps/compact/compact_heat_blind.csv) |
| One-form Hodge Laplacian (6.1b) | [`compact/hodge1.py`](../bm_cusps/compact/hodge1.py) | [`hodge1.json`](../bm_cusps/compact/hodge1.json), [`compact_hodge_vs_scalar.csv`](../bm_cusps/compact/compact_hodge_vs_scalar.csv) |
| Cellular Hodge, cone metric (6.1b–6.1d) | [`inverse/limits/pencil_checks.py`](../bm_cusps/inverse/limits/pencil_checks.py) | console output |
| Ribbon words, trace multiplicities (6.2) | [`inverse/limits/ribbon.py`](../bm_cusps/inverse/limits/ribbon.py), [`bmgraph.py`](../bm_cusps/bmgraph.py) | console output |
| Relative filter, trace 3, controls (6.3) | [`relative_decoder.py`](../bm_cusps/inverse/relative_decoder.py), [`slurm/relative.sbatch`](../bm_cusps/inverse/slurm/relative.sbatch), [`pilot.tsv`](../bm_cusps/inverse/slurm/pilot.tsv) | [`inverse/results/`](../bm_cusps/inverse/results), [`ground_truth.json`](../bm_cusps/inverse/results/ground_truth.json) |
| Five-length inversion (6.3) | [`evaluate_campaign.py`](../bm_cusps/inverse/evaluate_campaign.py), [`evaluate_lengths.py`](../bm_cusps/inverse/evaluate_lengths.py), [`lengths.tsv`](../bm_cusps/inverse/slurm/lengths.tsv) | [`inverse/cluster_results/`](../bm_cusps/inverse/cluster_results) (16 spectra), [`campaign.csv`](../bm_cusps/inverse/campaign.csv), [`lengths_campaign.csv`](../bm_cusps/inverse/lengths_campaign.csv) |
| Sunada pair, ambiguity study (6.4) | [`gassmann_pair.py`](../bm_cusps/inverse/limits/gassmann_pair.py), [`ambiguity_study.py`](../bm_cusps/inverse/limits/ambiguity_study.py) | [`gassmann_pair.json`](../bm_cusps/inverse/limits/gassmann_pair.json), [`ambiguity_n7.json`](../bm_cusps/inverse/limits/ambiguity_n7.json) |
| Dual filters, P1 requirements (6.5) | [`dual_filters.py`](../bm_cusps/inverse/limits/dual_filters.py), [`chirp_model.py`](../bm_cusps/inverse/limits/chirp_model.py), [`real_test_meshes.py`](../bm_cusps/inverse/limits/real_test_meshes.py), [`requirements.py`](../bm_cusps/inverse/limits/requirements.py) | [`real_test_meshes.json`](../bm_cusps/inverse/limits/real_test_meshes.json), [`requirements.json`](../bm_cusps/inverse/limits/requirements.json) |
| P2 elements (6.6) | [`p2/bmp2.py`](../bm_cusps/p2/bmp2.py), [`test_annulus.py`](../bm_cusps/p2/test_annulus.py), [`test_rates.py`](../bm_cusps/p2/test_rates.py), [`p2_spectrum.py`](../bm_cusps/p2/p2_spectrum.py), [`p2_decoder_test.py`](../bm_cusps/p2/p2_decoder_test.py) | [`p2/results/`](../bm_cusps/p2/results), [`rates_s12.json`](../bm_cusps/p2/rates_s12.json), [`requirements_P2.json`](../bm_cusps/inverse/limits/requirements_P2.json) |
| Certified spectra, r ≤ 40 and depth test (6.7) | [`slepc_spectrum.py`](../bm_cusps/inverse/slepc_spectrum.py), [`slepc_calibration.sbatch`](../bm_cusps/inverse/slurm/slepc_calibration.sbatch) (tasks 1–8, 9–12) | [`cluster_results_slepc/`](../bm_cusps/inverse/cluster_results_slepc) (`…_h0.06/0.04/0.03/0.02_…`, `…_d5.5/d8.5_…`) |
| Certified spectra, r ≤ 50 (6.7) | [`slepc_trace8.sbatch`](../bm_cusps/inverse/slurm/slepc_trace8.sbatch) | `…_P2_h{0.03,0.025}_d7.0_L2550_slepc.json` in the same folder |
| Certified spectra, r ≤ 100 (6.7) | [`slepc_trace10.sbatch`](../bm_cusps/inverse/slurm/slepc_trace10.sbatch), [`merge_windows.py`](../bm_cusps/inverse/merge_windows.py) | `…_P2_h{0.02,0.015}_d7.0_L10000_slepc.json`, slices and logs in [`trace10_windows/`](../bm_cusps/inverse/cluster_results_slepc/trace10_windows) |
| Inertia audit of the ARPACK spectra (6.7) | [`arpack_audit.sbatch`](../bm_cusps/inverse/slurm/arpack_audit.sbatch) | [`inverse/audit/`](../bm_cusps/inverse/audit) (16 reports) |
| Calibration, depth and decoder tables (6.7) | [`slepc_eval.py`](../bm_cusps/inverse/limits/slepc_eval.py) | [`slepc_eval/`](../bm_cusps/inverse/limits/slepc_eval) (CSV and JSON) |
| Cluster environment | [`setup_slepc_env.sh`](../bm_cusps/inverse/slurm/setup_slepc_env.sh) | PETSc/SLEPc, MUMPS, Open MPI |
| **Gaussian echoes and graph search (6.8)** | [`gaussian_echo.py`](../bm_cusps/inverse/limits/gaussian_echo.py), Java 28: [`java28/src/`](java28/src) | [`gaussian_echo/`](../bm_cusps/inverse/limits/gaussian_echo) (CSV and JSON), [`java28/images/`](java28/images) |

**License.** Code, data and figures in [`brooks-makover`](..) are under the [MIT license](../LICENSE). The manuscript in [`doc/`](doc) is not covered by it.

## Take-away

1. **The ribbon graph already determines the topology**: cusp cycles plus Euler characteristic give genus 3 exactly.
2. **Compactification is geometry, not just three extra points**: the first eigenvalue moves from 0.232 to 0.468.
3. **The spectrum remembers.** Weyl's law hears the genus (within 0.015 after extrapolation), the heat constant rounds to $g=3$ from the scalar spectrum alone, the Hodge Laplacian confirms $b_1=6$ and the scalar spectrum to $`10^{-4}`$. The relative filter counts the two shortest loops (2.034 on the finest mesh, 1.997 extrapolated), and certified P2 spectra give every loop count up to trace 9 from $`3.3\times10^5`$ unknowns ($r\le50$) and up to trace 10 from $`8.7\times10^5`$ ($r\le100$) with the dual filters.
4. **There are hard limits.** Sunada covers give different graphs with identical cusps and loop counts. The heat constant is not topological once cone points appear.
5. **A certificate of completeness does not certify the mesh.** A misread area bound left the first fine meshes unrefined; only the comparison across mesh widths revealed it.
6. **The filter decides how far one can hear.** The measured error floor lies two orders of magnitude below the assumed one. With a Gaussian window the same spectra give every count up to trace 18.
7. **This graph can be heard**, numerically and up to orientation, once its cusps and a reference surface are given: of 44,105 graphs with the same cusps only it and its mirror image fit. Within this class the exact truncated spectrum always determines the surface (6.8).

The reconstruction from computed spectra is reference-based and numerical. The corollary of 6.8 is exact, but it concerns one finite class and rests on the relative trace identity (2). Whether the genus stays audible on polyhedral metrics and across surfaces of different genus is the open benchmark.

## References

1. R. Brooks, E. Makover. *Random construction of Riemann surfaces.* J. Differential Geom. 68 (2004) 121–157. [arXiv:math/0106251](https://arxiv.org/abs/math/0106251v1)
2. D. Borthwick. *Introduction to spectral theory on hyperbolic surfaces.* In: Spectral Geometry, Proc. Sympos. Pure Math. 84, AMS 2012, 3–48.
3. D. Borthwick. *Spectral Theory: Basic Concepts and Applications.* GTM 284, Springer 2020.
4. F. Lander, E. Löffelholz, D. Taha, S. Trettel, A. Wienhard. *Illustrating hyperbolic surfaces with mesh embeddings.* [arXiv:2609.06766](https://arxiv.org/abs/2609.06766), 2026.
5. M. Levitin, A. Strohmaier. *Computations of eigenvalues and resonances on perturbed hyperbolic surfaces with cusps.* IMRN 2021(6) 4003–4050. [doi:10.1093/imrn/rnz157](https://doi.org/10.1093/imrn/rnz157)
6. E. Le Masson, T. Sahlsten. *Quantum ergodicity for Eisenstein series on hyperbolic surfaces of large genus.* Math. Ann. 389 (2024) 845–898.
7. J. Marklof. *Selberg's trace formula: an introduction.* LMS Lecture Note Ser. 397, CUP 2012, 83–119.
8. D. V. Vassilevich. *Heat kernel expansion: user's manual.* Phys. Rep. 388 (2003) 279–360.
9. D. N. Arnold, R. S. Falk, R. Winther. *Finite element exterior calculus, homological techniques, and applications.* Acta Numer. 15 (2006) 1–155.
10. R. Mizhaev. *Integer realization of an equivelar octahedron of genus 3.* [arXiv:2609.17700](https://arxiv.org/abs/2609.17700), 2026.
11. J. Cheeger. *Spectral geometry of singular Riemannian spaces.* J. Differential Geom. 18 (1983) 575–657.
12. A. Kokotov. *Compact polyhedral surfaces of an arbitrary genus and determinants of Laplacians.* [arXiv:0906.0717](https://arxiv.org/abs/0906.0717v1), 2009.
13. B. Petri, C. Thäle. *Poisson approximation of the length spectrum of random surfaces.* [arXiv:1605.00415](https://arxiv.org/abs/1605.00415v2), 2017.
14. Y.-L. Fang, A. Strohmaier. *Trace singularities in obstacle scattering and the Poisson relation for the relative trace.* Ann. Math. Québec 46 (2022) 55–75.
15. T. Sunada. *Riemannian coverings and isospectral manifolds.* Ann. of Math. 121 (1985) 169–186.
16. P. Buser. *Isospectral Riemann surfaces.* Ann. Inst. Fourier 36 (1986) 167–192.
17. R. Brooks, O. Davidovich. *Isoscattering on surfaces.* J. Geom. Anal. 13 (2003) 39–53. [arXiv:math/0205219](https://arxiv.org/abs/math/0205219)
18. V. Hernandez, J. E. Roman, V. Vidal. *SLEPc: a scalable and flexible toolkit for the solution of eigenvalue problems.* ACM TOMS 31 (2005) 351–362.
19. C. Campos, J. E. Roman. *Strategies for spectrum slicing based on restarted Lanczos methods.* Numer. Algorithms 60 (2012) 279–295.
20. P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent, J. Koster. *A fully asynchronous multifrontal solver using distributed dynamic scheduling.* SIAM J. Matrix Anal. Appl. 23 (2001) 15–41.

Page and equation references for every cited statement are in the [paper](doc/main.pdf).
