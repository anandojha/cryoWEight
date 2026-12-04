"""Unit tests for experimental cryo-EM alignment, bandpass, C2 swap, and unified dispatcher."""

import os
import shutil
import tempfile
import unittest

import mdtraj as md
import numpy as np

from cryoweight.likelihood import dispatcher as lk
from cryoweight.likelihood import experimental_cryoem as ec


def _make_symmetric_dimer_pdb(path):
    top = md.Topology()
    coords = []
    # Two chains rotated 180 deg around z so C2 swap maps chain 0 <-> chain 1 cleanly
    pts_a = np.array([[0.2, 0.1, 0.0], [0.4, 0.2, 0.3], [0.6, 0.1, 0.6]], dtype=np.float32)
    pts_b = np.array([[-0.2, -0.1, 0.0], [-0.4, -0.2, 0.3], [-0.6, -0.1, 0.6]], dtype=np.float32)
    for pts in (pts_a, pts_b):
        ch = top.add_chain()
        for idx, resseq in enumerate((50, 350, 650)):
            res = top.add_residue("ALA", ch, resSeq=resseq)
            top.add_atom("CA", md.element.carbon, res)
            coords.append(pts[idx])
    traj = md.Trajectory(np.asarray(coords, dtype=np.float32)[None, :, :], top)
    traj.save_pdb(path)
    return traj


class TestExperimentalCryoEM(unittest.TestCase):
    def test_kabsch_recovers_known_rotation_and_translation(self):
        rng = np.random.default_rng(11)
        target = rng.normal(size=(15, 3))
        angle = 0.73
        rot = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        moved = (target @ rot.T + np.array([3.0, -2.0, 5.5]))[None, :, :]
        aligned, rmsds = ec.kabsch_align(moved, np.arange(15), target)
        self.assertLess(float(rmsds[0]), 1e-10)
        self.assertTrue(np.allclose(aligned[0], target, atol=1e-10))

    def test_bandpass_and_effective_dof(self):
        mask = ec.bandpass_mask_numpy((128, 128), pixel_size=1.67, low_in_angstroms=27.0, high_in_angstroms=10.0)
        self.assertEqual(mask.shape, (128, 128))
        self.assertGreaterEqual(float(mask.min()), 0.0)
        self.assertLessEqual(float(mask.max()), 1.0)
        dof = ec.mask_degrees_of_freedom(mask)
        # Known effective DOF for 128x128 @ 1.67 A with [27, 10] A band is ~1145
        self.assertGreater(dof, 900.0)
        self.assertLess(dof, 1500.0)
        with self.assertRaises(ValueError):
            ec.bandpass_mask_numpy((64, 64), 1.0, 10.0, 20.0)

    def test_marginalized_gaussian_loss_prefers_correlated_image(self):
        rng = np.random.default_rng(3)
        computed = rng.normal(size=(32, 32))
        obs_match = 2.5 * computed - 0.7 + 0.05 * rng.normal(size=(32, 32))
        obs_noise = rng.normal(size=(32, 32))
        s, b = ec.optimal_scale_and_offset_numpy(computed, obs_match)
        self.assertGreater(s, 2.0)
        self.assertLess(b, -0.4)
        ll_match = ec.marginalized_gaussian_loss_numpy(computed, obs_match, dof=100.0)
        ll_noise = ec.marginalized_gaussian_loss_numpy(computed, obs_noise, dof=100.0)
        self.assertGreater(ll_match, ll_noise)

    def test_export_aligned_pdbs_and_c2_marginalization_via_dispatcher(self):
        tmp = tempfile.mkdtemp(prefix="cw_exp_test_")
        try:
            ref_pdb = os.path.join(tmp, "open.pdb")
            traj = _make_symmetric_dimer_pdb(ref_pdb)
            traj2 = md.join([traj, traj])
            dcd = os.path.join(tmp, "sel.dcd")
            traj2.save_dcd(dcd)

            # Dummy scorer returns distinct log-likelihoods for orig vs swap PDBs
            def fake_scorer(pdbs, spec):
                n_img = 10
                out = np.zeros((n_img, len(pdbs)), dtype=np.float64)
                for j, p in enumerate(pdbs):
                    base = os.path.basename(p)
                    out[:, j] = -2.0 if base.startswith("orig_") else -4.0
                return out

            cfg = {
                "likelihood": "experimental_cryoem",
                "inputs": {
                    "open_pdb": ref_pdb,
                    "half1_star": os.path.join(tmp, "h1.star"),
                    "half1_project_dir": tmp,
                },
                "cv": {"alignment_selection": "name CA and resSeq 600 to 700"},
                "cryojax": {
                    "band": [27.0, 10.0],
                    "likelihood_dof": 1145.0,
                    "atom_selection": "not element H",
                    "data_sign": "dark-on-light",
                    "marginalize_c2": True,
                },
            }
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            ll, meta = lk.log_likelihood_of(
                {
                    "cfg": cfg,
                    "root": tmp,
                    "output_directory": out_dir,
                    "simulation_traj": dcd,
                    "scorer_fn": fake_scorer,
                }
            )
            expected = np.logaddexp(-2.0, -4.0) - np.log(2.0)
            self.assertEqual(ll.shape, (10, 2))
            self.assertTrue(np.allclose(ll, expected, atol=1e-12))
            self.assertTrue(meta["marginalize_c2"])
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "log_lik_half1.npy")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
