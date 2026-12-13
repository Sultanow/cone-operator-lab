"""Rebuild Figure 2 (genus-3 Brooks-Makover surface, n=7, seed=12) from the ribbon data (sigma, tau).

    python run_all.py            # all stages (stage 3 takes ~10 min, 200k L-BFGS iterations)
    python run_all.py --from 4   # reuse layout.pkl, only assemble + render
Outputs: genus3_cusp_funnels.png, genus3_cusp_funnels.obj/.stl
"""
import subprocess, sys
stages = [('stage1_cut.py', []), ('stage2_tutte.py', []), ('stage3_layout.py', ['200000']),
          ('stage4_assemble.py', []), ('stage5_render.py', [])]
start = int(sys.argv[sys.argv.index('--from') + 1]) if '--from' in sys.argv else 1
for i, (s, args) in enumerate(stages, 1):
    if i < start:
        continue
    print(f'=== stage {i}: {s}', flush=True)
    subprocess.run([sys.executable, s] + args, check=True)
