# cryoWEight Examples

Each directory holds a self-contained configuration (`config.xml` or `config.json`), run script (`run.sh`), and documentation (`README.md`).

| Example | Likelihood | Solvent | Collective variables | Typical hardware |
|---|---|---|---|---|
| `chignolin/` | `synthetic_cryoem` | Explicit TIP3P | CA RMSD and radius of gyration | CPU or GPU |
| `trpcage/` | `synthetic_cryoem` | Implicit OBC2 | CA RMSD and radius of gyration | CPU or GPU |
| `ntl9/` | `synthetic_cryoem` | Implicit OBC2 | CA RMSD and radius of gyration | CPU or GPU |
| `adk/` | `synthetic_cryoem` | Explicit TIP3P | NMP and LID opening angles | GPU recommended |
| `hsp90/` | `experimental_cryoem` | Implicit GBn2 | NTD separation and interprotomer twist angle | Multi-GPU (OpenMM + CryoJAX) |
