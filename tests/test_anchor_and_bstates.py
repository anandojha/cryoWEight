"""Unit tests for posterior MAB anchoring, bstate filtering, single-context bstate build, and experimental round."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import mdtraj as md
import numpy as np

from cryoweight.pipeline.evaluate import evaluate_round
from cryoweight.pipeline.reweight import cluster_on_2d_grid, run_experimental_reweight_round
from cryoweight.we.anchor import (
    compute_em_mab_anchor,
    select_bottleneck_coords,
    write_em_bottleneck_file,
)
from cryoweight.we.sample_bstates import select_active_bstates

HERE = Path(__file__).resolve().parent


class TestAnchorBstatesAndExperimentalRound(unittest.TestCase):
    def test_posterior_anchor_selection_clamping_and_roundtrip(self):
        cv = np.array(
            [
                [55.0, 52.0],
                [50.0, 48.0],
                [46.0, 44.0],
                [42.0, 40.0],
                [28.0, 20.0],
            ],
            dtype=np.float64,
        )
        w = np.array([0.05, 0.25, 0.40, 0.25, 0.05], dtype=np.float64)
        anc = compute_em_mab_anchor(
            cv,
            w,
            sigma_sign="-",
            sigma_strategy="permissive",
            x_bounds=(30.5, 59.5),
            y_bounds=(25.5, 64.5),
        )
        # Raw anchor hits [28.0, 20.0] beyond -2sigma, clamped to [30.5, 25.5]
        self.assertEqual(anc["clamped_anchor"], [30.5, 25.5])
        tmp = tempfile.mkdtemp(prefix="cw_anc_")
        try:
            bn = Path(tmp) / "bottleneck_coordinates.txt"
            write_em_bottleneck_file(anc, bn)
            x_str, y_str = select_bottleneck_coords(bn, "permissive", "-")
            self.assertEqual((x_str, y_str), ("28.00", "20.00"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_asymmetric_active_bstate_filter(self):
        cv = np.column_stack((np.linspace(38.0, 56.0, 20), np.linspace(35.0, 53.0, 20)))
        w = np.linspace(20.0, 1.0, 20)
        w /= w.sum()
        chosen, chosen_w, info = select_active_bstates(
            cv,
            w,
            mass_cutoff=0.95,
            min_count=4,
            max_count=12,
            asymmetric_filter=True,
            sigma_sign="-",
            filter_sigma=1.0,
        )
        self.assertGreaterEqual(len(chosen), 4)
        self.assertLessEqual(len(chosen), 12)
        self.assertAlmostEqual(float(chosen_w.sum()), 1.0, places=10)
        self.assertTrue(np.all(cv[chosen, 0] <= info["filter_cv0_cutoff"] + 1e-12))

    def test_experimental_round_and_half2_eval_end_to_end(self):
        # Use shipped small chignolin implicit model PDB/DCD so OpenMM CPU runs in <1s
        model_pdb = HERE / "testdata" / "model_chignolin.pdb"
        model_dcd = HERE / "testdata" / "model_chignolin.dcd"
        tmp = tempfile.mkdtemp(prefix="cw_exp_round_")
        try:
            cfg = {
                "project": "chig_exp_test",
                "likelihood": "experimental_cryoem",
                "inputs": {
                    "open_pdb": str(model_pdb),
                    "closed_pdb_eval_only": str(model_pdb),
                    "half1_star": os.path.join(tmp, "h1.star"),
                    "half1_project_dir": tmp,
                    "half2_star": os.path.join(tmp, "h2.star"),
                    "half2_project_dir": tmp,
                },
                "cv": {
                    "cv_family": "rmsd_rg",
                    "cv_atom_selection": "name CA",
                    "alignment_selection": "name CA",
                },
                "md": {
                    "solvent_model": "implicit",
                    "forcefield": ["amber14-all.xml", "implicit/obc2.xml"],
                    "nonbonded_cutoff_nm": 2.0,
                    "temperature_K": 300.0,
                    "friction_per_ps": 1.0,
                    "timestep_ps": 0.002,
                    "platform": "CPU",
                },
                "cryojax": {
                    "band": [27.0, 10.0],
                    "likelihood_dof": 100.0,
                    "atom_selection": "not element H",
                    "data_sign": "dark-on-light",
                    "marginalize_c2": False,
                    "max_align_rmsd_A": 25.0,
                },
                "reweight": {
                    "cluster_bin_width_x": 0.5,
                    "cluster_bin_width_y": 0.5,
                    "em_iterations": 200,
                    "retain_prev_bstates": True,
                    "asymmetric_bstate_filter": True,
                    "asymmetric_filter_sigma": 1.0,
                    "bstate_mass_cutoff": 0.99,
                    "bstate_min_count": 3,
                    "bstate_max_count": 6,
                    "bstate_minimize_max_iterations": 10,
                    "bstate_md_steps": 5,
                    "sigma_sign": "+",
                    "sigma_strategy": "permissive",
                    "mab_x_bounds": [0.0, 10.0],
                    "mab_y_bounds": [0.0, 10.0],
                },
            }

            def fake_scorer(pdbs, spec):
                n_img = 20
                mat = np.zeros((n_img, len(pdbs)), dtype=np.float64)
                for j in range(len(pdbs)):
                    mat[:, j] = -10.0 + 0.5 * j
                return mat

            r0 = Path(tmp) / "reweight_run0"
            s0 = run_experimental_reweight_round(
                cfg, tmp, model_dcd, r0, seed=0, scorer_fn=fake_scorer
            )
            self.assertGreaterEqual(s0["n_bstates"], 3)
            self.assertTrue((r0 / "bstates" / "bstates.txt").is_file())
            self.assertTrue((r0 / "output" / "round_summary.json").is_file())
            self.assertTrue((r0 / "output" / "mergd_bins_wght_rescld.txt").is_file())

            # Round 1 retains parents from Round 0
            r1 = Path(tmp) / "reweight_run1"
            s1 = run_experimental_reweight_round(
                cfg, tmp, model_dcd, r1, prev_reweight_dir=r0, seed=1, scorer_fn=fake_scorer
            )
            self.assertEqual(s1["n_retained_parents"], s0["n_bstates"])

            # Evaluate withheld half2
            ev = evaluate_round(cfg, tmp, r1, score_half2=True, scorer_fn=fake_scorer)
            self.assertIn("half2_prefer_over_open_fraction", ev)
            self.assertIn("half2_gain_over_open_nats", ev)
            self.assertGreater(ev["half2_prefer_over_open_fraction"], 0.99)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
