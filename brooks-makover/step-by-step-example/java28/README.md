# Can you hear a graph? The round trip in Java 28

Companion code to the article *Can You Hear a Graph? Java 28 Listens to 70,000 Frequencies* (German: *Kann man einen Graphen hören? Java 28 lauscht 70.000 Frequenzen*), written for JAVAPRO. Pure Java, no external libraries, no build tool. Two inputs are precomputed: the frequencies (finite elements on a cluster) and the triangle mesh of the picture below (Python with NumPy and SciPy). The mathematics is explained step by step [one folder up](../README.md).

![Genus-3 surface with three cusps, path traced in Java](images/surface.png)

*The surface of the graph from two sides, path traced in plain Java. Black: the 21 seams. Gold: the two shortest closed loops. Red: here the circumference of a horn has shrunk to about 1; the spectra belong to a surface whose horns are cut off far beyond these rings. Code: [`Studio.java`](src/Studio.java) (camera, light, path tracing) and [`Scene.java`](src/Scene.java) (mesh, materials, intersection). Quick preview, about half a minute:* `java "@java28.args" src/HearTheGraph.java surface 4`

A graph with 14 nodes and 21 wires determines a hyperbolic surface with three handles and three cusps. The program gets only the **frequencies** of that surface (and a reference surface with known wiring), turns them into **echoes**, reads off **how many closed loops** of each length there are, and finds **the one graph** among 44,105 that fits, up to its mirror image.

## Run it

You need a JDK 28, for example an early-access build from [jdk.java.net/28](https://jdk.java.net/28/). Then, from this folder:

```bash
java @java28.args src/HearTheGraph.java             # graph -> surface -> frequencies -> echoes -> graph
java @java28.args src/HearTheGraph.java atlas       # images/atlas.png: the plane seen from inside
java @java28.args src/HearTheGraph.java surface 4   # images/surface.png: path traced, grainy preview, 30 seconds
java @java28.args src/HearTheGraph.java surface 160 # exactly the picture above, 160 samples per pixel, about 15 minutes on two cores
java @java28.args src/HearTheGraph.java flight      # images/flight/*.png: one lap along the shortest loop
java @java28.args src/HearTheGraph.java census      # exact: do the loop counts always give the graph away?
java @java28.args src/HearTheGraph.java bench       # the measurements below
```

The file [`java28.args`](java28.args) contains the launch options `--enable-preview --add-modules jdk.incubator.json,jdk.incubator.vector`. Without them the sources do not compile: value records are a preview feature in JDK 28, the JSON API and the Vector API are incubator modules.

In PowerShell, put the argument file in quotes: `java "@java28.args" src/HearTheGraph.java`. With `-Dlang=de` before the file name, the chart is labelled in German and saved as [`echogram_de.png`](images/echogram_de.png).

The spectra are read from [`../../bm_cusps/inverse/cluster_results_slepc`](../../bm_cusps/inverse/cluster_results_slepc); another folder can be set with `-Dspectra=...` before the file name.

## What comes out

```text
The wiring         0-29 1-6 2-4 3-17 5-21 7-15 8-23 9-14 10-27 11-33 12-41 13-39 16-35 18-32 19-30 20-37 22-36 24-31 25-38 26-34 28-40
Cusps, genus       [24, 14, 4], genus 3
Reference          cusps [24, 14, 4], genus 3
Reading 70,057 frequencies            272 ms
Listening                             186 ms
Building 44,105 suspects             1338 ms
Interrogation                         100 ms

 trace   echo at   strength   loops   truth   suspects left
     3    1.9248      2.000       2       2            3929
     4    2.6339      0.000       0       0            1715
     5    3.1336      2.994       3       3             116
     6    3.5255      1.011       1       1              54
     7    3.8497      3.000       3       3              10
     8    4.1269      0.010       0       0              10
     9    4.3693      1.996       2       2              10
    10    4.5849      3.000       3       3              10
    11    4.7791      6.973       7       7               6
    12    4.9558      0.012       0       0               6
    13    5.1180      4.981       5       5               4
    14    5.2678      0.012       0       0               4
    15    5.4072      2.004       2       2               4
    16    5.5373      0.034       0       0               4
    17    5.6595      4.016       4       4               4
    18    5.7745      4.061       4       4               2

Culprit: its mirror image
0-3 1-4 2-6 5-9 7-11 8-12 10-15 13-18 14-21 16-24 17-27 19-26 20-30 22-31 23-25 28-33 29-36 32-35 34-39 37-40 38-41

Culprit: our graph
0-3 1-4 2-6 5-9 7-10 8-12 11-15 13-18 14-21 16-24 17-27 19-28 20-26 22-30 23-33 25-36 29-37 31-39 32-40 34-41 35-38
```

![Echogram and remaining suspects](images/echogram.png)

Code: [`Echo.java`](src/Echo.java) (the numbers) and [`EchoChart.java`](src/EchoChart.java) (the drawing).

Top: the sound of the unknown surface as a function of time. A closed loop of length ℓ returns an echo at time ℓ, and the peak height counts the loops. The labels +1 and +2/3 mark the second and third lap of the two shortest loops, which count one half and one third each; the program subtracts them before it rounds. Bottom: how many graphs with the same cusps are still possible after each echo.

| ![The hyperbolic plane tiled by the 14 triangles](images/atlas.png) | ![One lap along the shortest loop](images/flight.gif) |
|---|---|
| Every pixel walks through the graph until it is home. Blue, orange, green: the cusps of length 24, 14, 4. White: the core. Gold: copies of the shortest loops. Code: [`Atlas.java`](src/Atlas.java), argument `atlas`. | One lap along the shortest loop, length 2 arcosh(3/2) = 1.9248. The last frame continues into the first. Code: [`Atlas.java`](src/Atlas.java), argument `flight`. |

## Files

| File | What it does | Java feature |
|---|---|---|
| [`HearTheGraph.java`](src/HearTheGraph.java) | the round trip, start here | compact source file, multi-file source launch |
| [`RibbonGraph.java`](src/RibbonGraph.java) | wiring, cusps, genus, exact loop counts, canonical form | record |
| [`Cx.java`](src/Cx.java), [`Moebius.java`](src/Moebius.java), [`Mat2.java`](src/Mat2.java), [`Vec3.java`](src/Vec3.java) | complex numbers, hyperbolic motions, integer matrices, 3D vectors | value records (JEP 401, preview) |
| [`Atlas.java`](src/Atlas.java) | the view from inside, one walk per pixel | value records |
| [`Echo.java`](src/Echo.java) | reads the spectra, sums the echoes, decodes integers | JSON API (JEP 540) and Vector API (JEP 548), incubating |
| [`Detective.java`](src/Detective.java) | builds all graphs with given cusps and crosses them out | structured concurrency (JEP 543) |
| [`Census.java`](src/Census.java) | compares all 44,105 graphs by exact loop counts: up to trace 61, every one is unique up to its mirror image | structured concurrency |
| [`Tiles.java`](src/Tiles.java) | parallel image rendering in strips | structured concurrency |
| [`Scene.java`](src/Scene.java), [`Studio.java`](src/Studio.java) | mesh with bounding-volume tree, small path tracer | value records |
| [`EchoChart.java`](src/EchoChart.java) | the chart above | Java2D |
| [`Bench.java`](src/Bench.java) | the measurements | |
| [`data/surface.obj`](data/surface.obj) | the surface with seams, cusps and shortest loops | made by [`tools/export_surface.py`](tools/export_surface.py) |
| [`tools/echo_check.py`](tools/echo_check.py) | independent check of the readout in NumPy; the full Python version with graph search is [`gaussian_echo.py`](../../bm_cusps/inverse/limits/gaussian_echo.py) | |

## Measurements

JDK 28 build 28+29 compiled from source, 2 vCPUs (Intel Xeon, 2.1 GHz, AVX-512), after warm-up: every task runs twice as often as it is measured, and only the second half counts. Not JMH. **The allocation figures are robust, the times hold only for this machine.** On an Apple M2 Max the JAVAPRO editors measured the same allocation (44.2 MB versus 0 bytes), but other speedups: 1.2 instead of 1.8 for value records, 4.9 instead of 7.8 for the clock hands and 2.0 instead of 2.3 for the Vector API (two doubles per register instead of eight).

| | Time | Allocated |
|---|---:|---:|
| 800 × 800 pixels, `record` | 43 ms (31–48) | 44.2 MB |
| 800 × 800 pixels, `value record` | 24 ms (21–29) | 0 B |
| 800 × 800 pixels, doubles unrolled by hand | 26 ms (25–28) | 0 B |
| 35 million terms, `Math.cos` in a loop | 328 ms | |
| 35 million terms, clock hands, plain loop | 42 ms | |
| 35 million terms, clock hands, Vector API | 18 ms | |

One thread; median and range over five JVM runs.

| Array of 5 million different elements | Bytes per element |
|---|---:|
| `record`, two `double` | 28 |
| `value record`, two `double` | 36 |
| `value record`, two `float` | 28 |
| `value record`, two `short` | 8 |

- The complete renderer of the disk (900 × 900 pixels, 16 samples, two threads) needs 1.0 s with `value` and 1.2 s without. Pictures bit-identical. Garbage collections per picture: 0 versus 5 to 6.
- The path tracer shows no measurable difference. Its hot loop already uses plain doubles.
- Arrays of `Cx` are not flattened: two doubles plus a null flag exceed the 64 bits that can be read and written atomically.

## How the readout works

The complete surface with its endless horns has a continuous spectrum above λ = 1/4. The spectra used here belong to the truncated surface: the horns are cut where their circumference is $`e^{-7}\approx0.0009`$, with a Dirichlet condition at the cut ([section 6.7](../README.md#67-certified-spectra-up-to-r--100)). The certificate that no eigenvalue is missing refers to the discretized problem.

For eigenvalues λ = 1/4 + r² and a blur ε = 0.035 the program sums

```math
E(t)=\frac{2\varepsilon\sqrt{2\pi}\,\sinh(t/2)}{t}\Bigl[\sum_j\cos(r_jt)\,e^{-\varepsilon^2r_j^2/2}\Big|_{\text{unknown}}-\sum_j\cos(r_jt)\,e^{-\varepsilon^2r_j^2/2}\Big|_{\text{reference}}\Bigr]+\text{known echoes of the reference}.
```

By Selberg's trace formula, $`E`$ is a sum of bells at the lengths $`2\,\mathrm{arcosh}(m/2)`$ of closed loops, with height one per loop and $`1/q`$ for its $`q`$-th lap. The horns contribute equally on both sides and cancel. Details, controls and limits: [section 6.8](../README.md#68-gaussian-echoes-single-out-the-graph).

This is numerical evidence for one graph, not a proof. 96 percent of the 44,105 graphs (42,527) are determined by the same 16 numbers up to mirror image, and all of them by the exact counts up to trace 61 (`census`). But for 28 nodes there are pairs that no such method can separate ([section 6.4](../README.md#64-what-cannot-be-heard-the-ribbon-graph-itself)).

## License

MIT, see [`LICENSE`](../../LICENSE). Rewire the graph, change the code, pass it on.
