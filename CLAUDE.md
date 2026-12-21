# Notes for contributors and coding assistants

- This repository is the MoM solver of Hertzon's "Planar MoM" solution type. Changes to the solver are made
  here (with a test in `tests/`), never as patches inside Hertzon. Hertzon pins a commit of this repository;
  after a change, move that pin in Hertzon's `pyproject.toml` and run `uv lock` there.
- Keep the public interface that Hertzon uses stable (`Model`, `Model.solve`, `rb_sweep`, `currents`,
  `farfield`, the geometry dictionary): add arguments with defaults instead of changing existing ones.
- Accuracy claims are measured against a 3D FEM reference (see `validation/`).
