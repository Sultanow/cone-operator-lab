# Three Levels, Two Ellipsoids

**Two different ellipsoids with the same first, second and fourth Dirichlet eigenvalue** — a preprint in README form, with a computer-assisted proof that runs in about five minutes (Eldar Sultanow, December 2026).

An ellipsoid is given by three numbers, its semi-axes. So three of its frequencies might be enough to recover it. This page shows that it matters *which* three.

```math
\boxed{\text{semi-axes }a\le b\le c}\to\boxed{\lambda_1,\ \lambda_2,\ \lambda_4}\to\boxed{\text{which semi-axes?}}
```

![Two ellipsoids and their first six eigenvalues](two_ellipsoids.png)

*The two bodies at the same scale, shortest axis up, longest axis to the right. The colors show the fourth vibration on the surface (its normal derivative; orange and blue have opposite signs, black lines are its zeros). Levels 1, 2 and 4 agree, level 3 does not. The two fourth vibrations look different, and that is the reason for the coincidence.* Code: [`make_figures.py`](make_figures.py).

## Results at a glance

A *level* is an eigenvalue $`\lambda_k`$ of $`-\Delta u=\lambda u`$ with $`u=0`$ on the boundary, numbered from 1 in increasing order and with multiplicity.

| Question | Answer | Status | Where |
|---|---|---|---|
| Can two boxes share levels 1, 2 and 4? | Yes, a two-parameter family of shapes, found by hand | proof | [Step 1](#step-1-two-boxes-by-hand) |
| **Can two ellipsoids?** | **Yes: semi-axes (1, 1.3, 1.69) and (0.8978316…, 1.6551343…, 1.6855680…)** | **computer-assisted proof** | [Step 5](#step-5-the-proof) |
| Is that an isolated accident? | No: every ellipsoid close enough to the first one has such a twin | proof, from the theorem | [Step 5](#step-5-the-proof) |
| Why does it happen? | Levels 4 and 5 change places, and the map from shapes to levels gets a crease | proof of the mechanism, numerical input | [Step 4](#step-4-why-there-are-twins-the-crease) |
| Which level tells the twins apart? | Level 3: 12.529 against 10.645 | proof | [Step 3](#step-3-the-pair) |
| Do levels 1, 2 and 3 determine an ellipsoid? | No counterexample in 1,600 shapes and 959 converged reconstructions | experiment, open | [Step 6](#step-6-and-the-first-three-levels) |

**Theorem.** *Let $`E`$ be the ellipsoid with semi-axes $`1`$, $`1.3`$, $`1.69`$. There is an ellipsoid $`E'`$ whose semi-axes differ from*

```math
0.897831607867,\qquad 1.655134375918,\qquad 1.685568057272
```

*by less than $`5\cdot10^{-7}`$, such that $`\lambda_k(E)=\lambda_k(E')`$ for $`k=1,2,4`$. The two are not congruent, and $`\lambda_3(E)\ne\lambda_3(E')`$.*

The equalities are exact, not numerical. Dirichlet eigenvalues scale like $`1/\text{length}^2`$, so the same holds for all common multiples of the two bodies.

## Contents

1. [Two boxes, by hand](#step-1-two-boxes-by-hand)
2. [The spectrum of an ellipsoid](#step-2-the-spectrum-of-an-ellipsoid)
3. [The pair](#step-3-the-pair)
4. [Why there are twins: the crease](#step-4-why-there-are-twins-the-crease)
5. [The proof](#step-5-the-proof)
6. [And the first three levels?](#step-6-and-the-first-three-levels)
7. [What was known](#what-was-known) · [What is not covered](#what-is-not-covered) · [Reproduce it](#reproduce-it) · [Take-away](#take-away) · [References](#references)

---

## Step 1: two boxes, by hand

The effect needs no computer. Take a box with sides $`\pi/\sqrt A\ge\pi/\sqrt B\ge\pi/\sqrt C`$, so $`A\le B\le C`$. Its eigenvalues are

```math
\ell^2A+m^2B+n^2C,\qquad \ell,m,n=1,2,3,\dots
```

With $`s=A+B+C`$ the lowest ones are $`s`$, then $`s+3A`$, and then, in an order that depends on the box, $`s+3B`$, $`s+3C`$, $`s+3(A+B)`$ and $`s+8A`$.

**Proposition.** *If $`B\le C`$, $`2A\le C\lt A+B`$ and $`3C\lt 8A`$, then the boxes*

```math
(A,\ B,\ C)\qquad\text{and}\qquad(A,\ C-A,\ A+B)
```

*have the same levels 1, 2 and 4. They are different boxes.*

*Proof.* The sum $`s`$ and the smallest number $`A`$ are the same (for the second box, $`C-A\ge A`$). So levels 1 and 2 agree. In the first box, $`s+3B\le s+3C`$, and $`s+3C`$ lies below $`s+3(A+B)`$ and $`s+8A`$. Level 4 is therefore $`s+3C`$. In the second box, put $`B'=C-A`$ and $`C'=A+B`$. Then $`s+3(A+B')=s+3C`$ lies below $`s+3C'=s+3(A+B)`$ and below $`s+8A`$, and level 4 is again $`s+3C`$. The boxes differ because $`C'=A+B>C`$. ∎

**Example.** $`(1,2,\tfrac52)`$ and $`(1,\tfrac32,3)`$:

| Level | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| $`A,B,C=1,\ 2,\ 2.5`$ | 5.5 | 8.5 | **11.5** | 13 | 13.5 | 14.5 |
| $`A,B,C=1,\ 1.5,\ 3`$ | 5.5 | 8.5 | **10** | 13 | 13.5 | 14.5 |

Of the first six levels, only the third one differs. Look at *why* level 4 agrees: in the first box it belongs to the vibration $`(1,1,2)`$, with two bulges along the shortest side. In the second box it belongs to $`(2,2,1)`$. The same number has a different origin. **A level is a position in a list, not a vibration**, and the whole page rests on that.

## Step 2: the spectrum of an ellipsoid

For an ellipsoid there is no formula, but there is a convenient form. The substitution $`y_i=a_iX_i`$ for the coordinates $`y`$ of a point turns the ellipsoid into the unit ball and $`-\Delta`$ into

```math
A(x)=-x_1\partial_1^2-x_2\partial_2^2-x_3\partial_3^2,\qquad x=\Bigl(\frac1{a^2},\frac1{b^2},\frac1{c^2}\Bigr).
```

All ellipsoids live on one ball, and the shape enters linearly. Three facts follow at once and carry the proof of Step 5:

* **Parity.** $`A(x)`$ commutes with the three reflections $`X_i\to-X_i`$. So the spectrum splits into eight classes that do not mix. We write a class as three digits, 1 for odd: `100` is odd along the shortest axis, `001` along the longest.
* **Monotonicity.** Every level increases with each $`x_i`$.
* **Concavity.** The lowest eigenvalue of a class is a minimum of functions that are linear in $`x`$, so it is concave in $`x`$. The same is true for the sum of the lowest two.

Numerically, polynomials that vanish on the sphere give a Galerkin method without a mesh ([`galerkin.py`](galerkin.py)). For the bodies on this page, the first eight levels change by less than $`10^{-11}`$ between degree 26 and degree 36.

## Step 3: the pair

| Level | $`E`$: (1, 1.3, 1.69) | class | $`E'`$: (0.89783, 1.65513, 1.68557) | class |
|---:|---:|:---:|---:|:---:|
| 1 | 6.339169 | `000` | 6.339169 | `000` |
| 2 | 10.534609 | `001` | 10.534609 | `001` |
| 3 | **12.529084** | `010` | **10.644729** | `010` |
| 4 | 15.752372 | **`100`** | 15.752372 | **`000`** |
| 5 | 16.095514 | `000` | 15.768689 | `011` |
| 6 | 17.940467 | `011` | 16.951138 | `000` |

It is the story of the boxes again. In $`E`$, level 4 is a vibration with two bulges along the shortest axis. In $`E'`$ it is a vibration that is even in all three directions, with four lobes around the rim. The body $`E'`$ is nearly a flattened spheroid, and its volume is 14 % larger (10.492 against 9.203).

## Step 4: why there are twins: the crease

Follow the two vibrations through the space of shapes. Let $`\mu`$ be the lowest eigenvalue of class `100`, and $`\nu`$ the second one of class `000`. Both depend analytically on the shape, and level 4 is the smaller one, $`\lambda_4=\min(\mu,\nu)`$, as long as nothing else interferes. Where $`\mu=\nu`$, level 4 changes from one vibration to the other. The map from shapes to $`(\lambda_1,\lambda_2,\lambda_4)`$ stays continuous there, but it gets a crease.

**Lemma (a crease makes twins).** *Let $`\lambda_1,\lambda_2,\mu,\nu`$ be continuously differentiable near a point $`p`$ with $`\mu(p)=\nu(p)`$, and put $`F_\mu=(\lambda_1,\lambda_2,\mu)`$, $`F_\nu=(\lambda_1,\lambda_2,\nu)`$. If $`\det DF_\mu(p)`$ and $`\det DF_\nu(p)`$ have opposite signs, then every neighborhood of $`p`$ contains two different points at which $`(\lambda_1,\lambda_2,\min(\mu,\nu))`$ takes the same value.*

*Proof.* The determinants differ, so $`\nabla\mu(p)\ne\nabla\nu(p)`$, and $`\Sigma=\{\mu=\nu\}`$ is a smooth surface near $`p`$. Both maps are local diffeomorphisms, and they agree on $`\Sigma`$. Hence $`G=F_\mu^{-1}\circ F_\nu`$ is a local diffeomorphism that fixes every point of $`\Sigma`$, and $`\det DG(p)\lt0`$. So $`G`$ exchanges the two sides of $`\Sigma`$. Take $`q`$ close to $`p`$ with $`\nu(q)\lt\mu(q)`$. Then $`q'=G(q)`$ lies on the other side, where $`\mu\lt\nu`$, and $`F_\mu(q')=F_\nu(q)`$. At both points the third component is the smaller one of $`\mu`$ and $`\nu`$. ∎

The map $`G`$ works like a mirror: it sends every body on one side of the crease to its twin on the other. For the boxes, the mirror is the linear map $`(A,B,C)\mapsto(A,C-A,A+B)`$ of Step 1, and the crease is the plane $`C=A+B`$.

For ellipsoids, [`pair.py`](pair.py) finds the crease numerically. The determinants are those of the derivatives of $`\log\lambda`$ by the logarithms of the semi-axes:

| $`b`$ | $`c`$ on the crease | level 4 = level 5 | level 6 | $`\det DF_\mu`$ | $`\det DF_\nu`$ | twins exist from $`c=`$ | twin at that end |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1.10 | 1.74209 | 16.6109 | 20.8150 | −0.3665 | +0.0010 | 1.6866 | (0.8169, 1.6798, 1.6798) |
| 1.20 | 1.73607 | 16.0893 | 19.0663 | −0.3516 | +0.0029 | 1.6811 | (0.8581, 1.6752, 1.6753) |
| 1.30 | 1.73058 | 15.6759 | 17.6895 | −0.3340 | +0.0067 | 1.6768 | (0.8949, 1.6721, 1.6721) |
| 1.40 | 1.72479 | 15.3431 | 16.5895 | −0.3152 | +0.0151 | 1.6734 | (0.9278, 1.6699, 1.6699) |
| 1.50 | 1.71704 | 15.0736 | 15.7071 | −0.2965 | +0.0373 | 1.6707 | (0.9573, 1.6685, 1.6685) |
| 1.60 | 1.70134 | 14.8649 | 15.0296 | −0.2789 | +0.1191 | 1.6685 | (0.9837, 1.6676, 1.6676) |

(shortest semi-axis 1). The signs are opposite at every point, so there are twins all along the crease.

![The crease in the plane of shapes, and the levels between the two bodies](crease.png)

***(a)** Every ellipsoid is a point in this plane, up to scaling. Bodies in the purple strip have a twin in the green region, and arrows lead to it. The bold arrow is the pair of the theorem. **(b)** The levels on the straight way (in the logarithms of the semi-axes) from $`E`$ to $`E'`$. The gray band marks level 4: it rises with one vibration and falls with the other.*

**Where the twins end.** In the last column, the twin has two equal axes. There the mirror image leaves the region $`b\le c`$, and the numbers change their roles. Up to the accuracy of the computation, a triaxial ellipsoid and a flattened spheroid then share levels 1, 2 and 4. The boxes behave in the same way: the strip of Step 1 ends at $`C=2A`$, where the second box has two equal sides.

## Step 5: the proof

The numbers above say that the levels agree to many digits. They do not say that they are equal, nor that they are levels 1, 2 and 4: a method can overlook an eigenvalue. The script [`theorem.py`](theorem.py) closes both gaps with four tools.

**1. An eigenvalue in a small interval** ([`certificate.py`](certificate.py)). If $`u`$ vanishes on the sphere, then for any number $`\lambda`$ some eigenvalue of $`A(x)`$ lies within $`\|A(x)u-\lambda u\|/\|u\|`$ of $`\lambda`$. If $`u`$ belongs to a parity class, so does the eigenvalue. We take polynomials with rational coefficients and rational $`x`$. Then the squares of both norms are rational up to a common factor, and the bound is computed without any rounding. Degree 18 gives a radius of about $`3\cdot10^{-8}`$ or less.

**2. No eigenvalue overlooked** ([`count.py`](count.py)). Upper bounds for the number of eigenvalues come from Crouzeix–Raviart elements: piecewise linear functions on tetrahedra that are continuous only on average over each face. Let $`h`$ be the largest diameter of a tetrahedron and $`\mu_k`$ the discrete eigenvalues on a polyhedron $`P`$. Then

```math
\lambda_k(P)\ \ge\ \frac{\mu_k}{1+\kappa^2h^2\mu_k},\qquad \kappa^2=\frac1{\pi^2}+\frac1{120}.
```

This type of bound is due to Carstensen and Gedicke [[8]](#references) and Liu [[9]](#references). The constant takes two lines. For $`u\in H^1`$ let $`w`$ be $`u`$ minus its interpolation, so $`w`$ has mean zero on every face. On a tetrahedron $`T`$, the Poincaré inequality for convex sets [[10]](#references) gives $`\|w-\bar w\|\le\frac h\pi\|\nabla w\|`$ with the mean value $`\bar w`$. The divergence theorem gives $`3\int_Tw=-\int_T(x-m)\cdot\nabla w`$ with the centroid $`m`$, hence $`|T|\,\bar w^2\le\frac{h^2}{120}\|\nabla w\|^2`$. If $`P`$ contains the ellipsoid, then $`\lambda_k(E)\ge\lambda_k(P)`$. By symmetry, one octant and one parity class at a time suffice. The number of discrete eigenvalues below a threshold is the number of negative pivots of a sparse factorization (Sylvester's law of inertia).

With 13,824 tetrahedra the count allows at most five eigenvalues below 16.11 for $`E`$, and at most five below 15.78 for all bodies near $`E'`$. Tool 1 finds five in each case, in the right classes. So nothing is missing, and the numbering is proved.

**3. Derivatives from values.** For a function that is increasing and concave in $`x`$, difference quotients bound the derivative from both sides. The functions $`\lambda_1`$ and $`\lambda_2`$ are the lowest eigenvalues of their classes, and $`\lambda_4(E')`$ is the sum of the lowest two of class `000` minus the lowest one. So certified values at seven points bound the Jacobian matrix on a whole box, and no eigenfunction has to be controlled.

**4. An exact solution.** Krawczyk's method [[11]](#references) turns this into existence. Let $`t`$ be the vector of levels 1, 2, 4 of $`E`$, let $`\tilde x`$ be the approximate twin, $`F`$ the map to its levels 1, 2, 4, and $`R`$ an approximate inverse of the Jacobian matrix. If

```math
|R(F(\tilde x)-t)|_i+\sum_j\bigl|I-R\,DF\bigr|_{ij}\,r<r\qquad(i=1,2,3)
```

for all values of $`DF`$ on the box of radius $`r`$ around $`\tilde x`$, then $`x\mapsto x-R(F(x)-t)`$ maps the box into itself and is a contraction. Its fixed point solves $`F(x)=t`$ **exactly**. The output, in full:

```text
body, semi-axes 1, 1.3, 1.69
  at most 5 eigenvalues below 16.11: 13824 elements, h = 0.177, loss 5.5 %
  level 1, even         6.3391693837 +- 3e-13
  level 2, odd in z     10.5346094872 +- 1e-09
  level 3, odd in y     12.5290840966 +- 2e-09
  level 4, odd in x     15.7523724278 +- 1e-08
  level 5, even         16.0955141993 +- 3e-08
box around the twin, semi-axes 0.8978316079 1.6551343759 1.6855680573
  at most 5 eigenvalues below 15.78: 13824 elements, h = 0.183, loss 5.8 %
  level 1, even         6.3391693837 +- 2e-06
  level 2, odd in z     10.5346094872 +- 4e-06
  level 3, odd in y     10.6447287701 +- 4e-06
  level 4, even         15.7523724278 +- 7e-06
  level 5, odd in y, z  15.7686894370 +- 7e-06
Jacobian matrix of levels 1, 2, 4 on the box
      3.1025    3.4627    3.4843   +- 0.0403
      3.6616    4.1944   12.6748   +- 0.0823
      4.1788   12.2621   17.3092   +- 0.2256
  x_1: shift 5.9e-09, contraction 0.171, together 0.200 of the radius
  x_2: shift 5.8e-09, contraction 0.145, together 0.174 of the radius
  x_3: shift 4.7e-10, contraction 0.047, together 0.050 of the radius
PROVED: exactly one x in the box has the levels 1, 2, 4 of
the body   (260 s)
```

The intervals in the second block are wide because they hold for all bodies in the box, not for one. The intervals of levels 3, 4 and 5 stay disjoint, so level 4 is simple and keeps its number. ∎

**Corollary.** *Every ellipsoid close enough to $`E`$ has a twin with the same levels 1, 2 and 4.* The Jacobian matrix at $`E'`$ is invertible and the first five levels of both bodies are simple. So the solution moves continuously with $`E`$, by the implicit function theorem.

## Step 6: and the first three levels?

The levels 1, 2 and 3 behave differently in every experiment ([`first_three.py`](first_three.py)):

* **No fold.** On a grid of 1,600 shapes (middle to shortest axis up to 4, longest to middle up to 5), the determinant for levels 1, 2, 3 is always positive. For levels 1, 2, 4 it is negative for 33 shapes, all below the crease.
* **No second solution.** For 200 random ellipsoids with five random starts each, Newton's method returned to the same axes 959 times, never found other axes, and failed to converge 41 times.

This is evidence, not a proof. **Open question: do the first three Dirichlet eigenvalues determine an ellipsoid?**

There are two reasons for caution. For long bodies the determinant gets as small as $`2\cdot10^{-7}`$, so the third level then says very little that the first two do not say. And for boxes the answer is no. As soon as $`B>\tfrac83A`$, level 3 is $`s+8A`$ and carries no new information. For example, $`(1,3,5)`$ and $`(1,4,4)`$ share the levels 9, 12, 17 and differ only at level 4 (18 against 21).

## What was known

* **Ellipses.** Liu and Zhang proved in December 2026 that the first two Dirichlet eigenvalues determine an ellipse [[1]](#references). They also use parity classes. In the plane, the two candidates for level 2 meet only at the disk, so there is no crease.
* **Triangles.** Chang and DeTurck showed that finitely many eigenvalues determine a triangle, with a number that depends on the first two [[2]](#references). Antunes and Freitas found numerically that levels 1, 2, 3 seem to suffice and that levels 1, 2, 4 do not [[3]](#references). Gómez-Serrano and Orriols proved the second statement with computer assistance [[4]](#references). The theorem above is the counterpart for ellipsoids. The mechanism described for triangles is a saddle point of $`\lambda_4/\lambda_1`$; here it is a crossing of two levels.
* **The full spectrum.** Hezari and Zelditch proved that bounded analytic domains with the symmetries of an ellipsoid are determined by their Dirichlet spectrum within that class, if one axis length is fixed and some generic conditions hold [[5]](#references). In the plane, ellipses of small eccentricity are determined among all smooth domains [[6]](#references).

We found no earlier result on ellipsoids and finitely many eigenvalues (web and arXiv search, December 2026). Hints are welcome.

**A practical remark.** Large spectra are computed by programs, and programs overlook levels. In our benchmark on a triaxial ellipsoid [[7]](#references), checking for missing levels was a large part of the work. The pair shows on a small scale why: a list of correct eigenvalues without their numbers does not determine the body.

## What is not covered

* The certificates of tool 1 use exact rational arithmetic. The count of tool 2 uses double precision with an error bound computed afterwards: rounding errors add up to about $`2\cdot10^{-10}`$, and $`7\cdot10^{-9}`$ would be allowed. For the entries of the matrices we assume a relative error of at most $`10^{-12}`$; the elements are well shaped (condition number below 8). No proof assistant was used, and nobody else has checked the code yet.
* The table in Step 4, the figure and the end of the strip are numerical. The theorem does not depend on them.
* We do not know whether a body can have more than one twin.

## Reproduce it

```bash
pip install -r requirements.txt
python boxes.py          # Step 1, exact, a second
python pair.py           # Steps 3 and 4, less than a minute
python theorem.py        # Step 5, the proof, about 5 minutes
python first_three.py    # Step 6, about 6 minutes
python tests.py          # about 10 minutes
python make_figures.py   # both figures, a minute
```

Times are for two cores without a GPU. The recorded output is in [`results.txt`](results.txt). The tests compare the count with the ball, where all eigenvalues are known, and check that `theorem.py` refuses three false claims: a slightly different body, a slightly shifted twin, and a threshold above level 6.

## Code and data

| Result | Code |
|---|---|
| Boxes (Step 1) | [`boxes.py`](boxes.py) |
| Levels of ellipsoids without a mesh (Step 2) | [`galerkin.py`](galerkin.py) |
| Crease and twins (Steps 3–4) | [`inverse.py`](inverse.py), [`pair.py`](pair.py) |
| Proof (Step 5) | [`theorem.py`](theorem.py), [`certificate.py`](certificate.py), [`count.py`](count.py) |
| First three levels (Step 6) | [`first_three.py`](first_three.py) |
| Tests, figures, output | [`tests.py`](tests.py), [`make_figures.py`](make_figures.py), [`results.txt`](results.txt) |

## Take-away

1. **Three numbers for three unknowns are not enough by themselves.** Levels 1, 2 and 4 do not determine an ellipsoid.
2. **The reason is a change of places.** Where two vibrations swap their positions in the list, the map from shapes to levels gets a crease, and a crease with opposite orientations always makes twins.
3. **Boxes show the same effect with integers and fractions.**
4. **Completeness is information.** The level that is left out, number 3, is the one that tells the twins apart.
5. **Whether levels 1, 2 and 3 suffice is open.** All experiments say yes for ellipsoids, but for boxes the answer is no.

## References

1. X. Liu, L. Zhang. *Hearing the Shape of an Ellipse from the First Two Eigenvalues.* [arXiv:2612.16998](https://arxiv.org/abs/2612.16998), 2026.
2. P.-K. Chang, D. DeTurck. *On hearing the shape of a triangle.* Proc. Amer. Math. Soc. 105 (1989) 1033–1038. [doi:10.1090/S0002-9939-1989-0953738-7](https://doi.org/10.1090/S0002-9939-1989-0953738-7)
3. P. R. S. Antunes, P. Freitas. *On the inverse spectral problem for Euclidean triangles.* Proc. R. Soc. A 467 (2011) 1546–1562. [doi:10.1098/rspa.2010.0540](https://doi.org/10.1098/rspa.2010.0540)
4. J. Gómez-Serrano, G. Orriols. *Any three eigenvalues do not determine a triangle.* J. Differential Equations 275 (2021) 920–938. [doi:10.1016/j.jde.2020.11.002](https://doi.org/10.1016/j.jde.2020.11.002), [arXiv:1911.06758](https://arxiv.org/abs/1911.06758)
5. H. Hezari, S. Zelditch. *Inverse spectral problem for analytic $`(\mathbb Z/2\mathbb Z)^n`$-symmetric domains in $`\mathbb R^n`$.* Geom. Funct. Anal. 20 (2010) 160–191. [doi:10.1007/s00039-010-0059-6](https://doi.org/10.1007/s00039-010-0059-6), [arXiv:0902.1373](https://arxiv.org/abs/0902.1373)
6. H. Hezari, S. Zelditch. *One can hear the shape of ellipses of small eccentricity.* Ann. of Math. 196 (2022) 1083–1134. [doi:10.4007/annals.2022.196.3.4](https://doi.org/10.4007/annals.2022.196.3.4)
7. E. G. Sultanow, A. Hatziiliou, L. Faubel-Teich, M. Amir. *Hearing Ellipsoids: A Benchmark of Krylov, Spectral Galerkin, and Filter Diagonalization Eigensolvers.* AppliedMath 6 (2026) 179. [doi:10.3390/appliedmath6110179](https://doi.org/10.3390/appliedmath6110179), code in [`ellipsoid-benchmark`](../ellipsoid-benchmark)
8. C. Carstensen, J. Gedicke. *Guaranteed lower bounds for eigenvalues.* Math. Comp. 83 (2014) 2605–2629. [doi:10.1090/S0025-5718-2014-02833-0](https://doi.org/10.1090/S0025-5718-2014-02833-0)
9. X. Liu. *A framework of verified eigenvalue bounds for self-adjoint differential operators.* Appl. Math. Comput. 267 (2015) 341–355. [doi:10.1016/j.amc.2015.03.048](https://doi.org/10.1016/j.amc.2015.03.048)
10. M. Bebendorf. *A note on the Poincaré inequality for convex domains.* Z. Anal. Anwend. 22 (2003) 751–756. [doi:10.4171/ZAA/1170](https://doi.org/10.4171/ZAA/1170)
11. R. Krawczyk. *Newton-Algorithmen zur Bestimmung von Nullstellen mit Fehlerschranken.* Computing 4 (1969) 187–201. [doi:10.1007/BF02234767](https://doi.org/10.1007/BF02234767)
