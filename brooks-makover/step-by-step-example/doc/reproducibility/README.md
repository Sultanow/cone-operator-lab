# Reproduction and provenance — 16 September 2026

This manuscript uses **brooks-makover**, not ellipsoid-benchmark. The original supplied ZIP is unchanged. `main.tex` includes `methods-results.tex`; the original `sammler.tex` and ellipsoid illustrations are retained as unused source material and are not part of the compiled manuscript.

## Sources

- Upstream: https://github.com/Sultanow/cone-operator-lab
- Reviewed snapshot: `f133d5833080756c6c7be2bdf64e90db19b50f23` (bm_cusps 0.4.1, schema 4).
- `data/examples/`: 15 archived upstream result JSONs, representing 14 distinct `(n, seed)` pairs. Tables and plots use the smallest stored h for each pair; both resolutions of (32,1) are retained in the refinement table. These runs were NOT all freshly recomputed. This is an illustrative collection, not a representative ensemble.
- `data/same-surface/`: previously generated local visualization, based on upstream `e6263b440ebe7eec35924b52527ee9a1fe0b7c47`. The mesh was NOT regenerated with the current solver. Its metadata and validation results are bundled. The spectral map has 440 detected intersecting pairs of non-adjacent triangles; it is not an embedding certificate.
- `data/fresh-smoke.json`: newly executed small current-version FEM example, n=4, seed=11, h=0.1, T_ext=2. This is distinct from the older T_ext=0 visualization.
- `manifest.json`: input SHA-256 hashes and the figure-generation environment.

## Rebuild manuscript artifacts

Use Python with numpy, matplotlib and networkx. The full FEM solver additionally requires the dependencies documented by the pinned upstream code, including scipy and triangle.

From the manuscript directory:

```sh
python reproducibility/build_results.py
python reproducibility/render_same_surface.py
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The generators write the figures in `figures/brooks-makover/` and the table fragments in `tables/`. The table fragments intentionally include the final booktabs bottom rule. Code listings use listings, without shell escape.

## Fresh checks performed

From the pinned checkout's `brooks-makover` directory:

```sh
python validation/selftest.py --full
python selftest.py
```

The first command completed successfully, including the Bolza execution. Its observed relative eigenvalue difference is 0.08%; the Bolza self-test checks successful execution, not a certified error tolerance. The second command reported **one failed check**, caused by a stale expected H4 output string. See logs and REVIEW.md. Therefore this bundle does not claim that all production tests pass.

From `brooks-makover/bm_cusps`, the following scan and FEM path was executed successfully:

```sh
python graph_scan.py --n 4 --seeds 11 12 --W 6 --out scan.csv
python run_bm.py --n 4 --seed 11 --h 0.1 --T-ext 2 \
  --neig 12 --W 6 --graph-from scan.jsonl --out sample.json
```

`graph_example.py` was also run successfully with that directory on PYTHONPATH. Set PYTHONPATH to the absolute path of the pinned `bm_cusps` directory and invoke the example from the manuscript directory.

## Scope

The numerical results are not certified spectral enclosures. Mesh sensitivity, independent references and small pipeline checks are different kinds of evidence. No statistical universality, full-pipeline convergence or new geometric theorem is inferred. Existing introduction references were retained; this update is not a comprehensive bibliographic audit.

## Marked review version

`main.tex` now defaults to colour-marked additions and revisions relative to the original ZIP. See `CHANGES.md`. Set `\showchangesfalse` instead of `\showchangestrue` for an unmarked build. `Hearing_the_Graph_marked.pdf` is the marked output; `Hearing_the_Graph.pdf` retains the previously compiled unmarked manuscript.
