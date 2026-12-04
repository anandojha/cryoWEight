# Examples

<table width="100%">
<thead><tr><th align="left">System</th><th align="left">Transition and solvent</th><th align="left" nowrap>Likelihood</th></tr></thead>
<tbody>
<tr><td><a href="./chignolin"><code>chignolin/</code></a></td><td>CLN025 hairpin unfolding in explicit TIP3P water</td><td nowrap>Synthetic cryo-EM</td></tr>
<tr><td><a href="./ntl9"><code>ntl9/</code></a></td><td>NTL9 protein folding in implicit OBC2 solvent</td><td nowrap>Synthetic cryo-EM</td></tr>
<tr><td><a href="./adk"><code>adk/</code></a></td><td>Adenylate kinase closed to open transition in explicit TIP3P water</td><td nowrap>Synthetic cryo-EM</td></tr>
<tr><td><a href="./hsp90_homodimer"><code>hsp90_homodimer/</code></a></td><td>Human Hsp90 alpha homodimer open to closed transition in implicit GBn2 solvent</td><td nowrap>Experimental cryo-EM (EMPIAR-11028)</td></tr>
</tbody>
</table>

Each folder has 100 starting MD frames, `WE_files/`, `run.sh`, `submit.sh`, and a README with inputs and production scaling settings. Defaults run 2 reweighting rounds and 2 WE iterations per round.

## Running a copy outside the repository

The scripts find cryoWEight in parent folders or the installed package. For a copy stored elsewhere, export the checkout path once.

```bash
export CRYOWEIGHT_ROOT=~/cryoWEight
```
