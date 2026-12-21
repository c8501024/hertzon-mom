# Two metal layers against 3D FEM

Two cases on a 2 × 0.508 mm stack (`cases.py`): A, a half-wave resonator on the inner layer crossing under the
top line; B, a via from the top line to an open stub on the inner layer.

    python mom_ml.py A fast; python mom_ml.py A fine; python mom_ml.py B fast; python mom_ml.py B fine
    python plot_cmp.py        # -> vergleich_mehrlagen.png

`fem_A_fine.json` and `fem_B_fine.json` are the FEM references (EMerge, adaptive, converged to ΔS < 0.005,
lumped ports, 30 mm wide board). They were made with
`python fem_ml.py A 0.25 4.8e9 6.2e9 57 0.005 _fine` and `python fem_ml.py B 0.25 3.4e9 4.8e9 57 0.005 _fine`.

Case C, stripline (top ground plane at interface 2): an open stub and a via-shorted stub on the inner layer.

    python mom_sl.py fast; python mom_sl.py fine
    python fem_sl_wp.py 4.5e9 5.1e9 31 0.005 _wp_lo     # -> fem_C_wp_lo.json (about 146,000 tetrahedra, 11 GB)

The FEM uses wave ports in 3 mm shielded feeds in front of the board edges, de-embedded analytically. A lumped
port in a stripline (`fem_sl.py`) drives the parallel-plate mode and is not a usable reference.
