"""Unit tests for dimer_domain_twist (Hsp90) CV family, alignment RMSD, and custom CV hook."""

import types
import sys
import unittest

import mdtraj as md
import numpy as np

from cryoweight.cv import families as cvf


def _make_synthetic_dimer(ntd_a_pos, ntd_b_pos, mid_a_pos, mid_b_pos, ctd_a_pos, ctd_b_pos):
    """Build a minimal 2-chain CA-only mdtraj.Trajectory with NTD(15), MD(300), CTD(650)."""
    top = md.Topology()
    coords = []
    for chain_pos in (
        [(15, ntd_a_pos), (300, mid_a_pos), (650, ctd_a_pos)],
        [(15, ntd_b_pos), (300, mid_b_pos), (650, ctd_b_pos)],
    ):
        chain = top.add_chain()
        for resseq, pos in chain_pos:
            res = top.add_residue("ALA", chain, resSeq=resseq)
            top.add_atom("CA", md.element.carbon, res)
            coords.append(pos)
    xyz = np.asarray(coords, dtype=np.float32)[None, :, :] / 10.0  # Angstrom -> nm
    return md.Trajectory(xyz, top)


class TestCVFamiliesExperimental(unittest.TestCase):
    def test_dimer_separation_and_exact_90_degree_twist(self):
        # mid_a at (0,0,0), mid_b at (0,0,10) -> axis b1 along +z
        # ntd_a at (10,0,0), ntd_b at (0,10,10) -> dihedral NTD_A - MD_A - MD_B - NTD_B = +90 deg
        traj = _make_synthetic_dimer(
            ntd_a_pos=[10.0, 0.0, 0.0],
            ntd_b_pos=[0.0, 10.0, 10.0],
            mid_a_pos=[0.0, 0.0, 0.0],
            mid_b_pos=[0.0, 0.0, 10.0],
            ctd_a_pos=[-5.0, 0.0, 0.0],
            ctd_b_pos=[-5.0, 0.0, 10.0],
        )
        cfg = {"cv_family": "hsp90_clamp_twist"}
        out = cvf.cv_of(traj, traj, cfg)
        expected_d = np.linalg.norm([10.0, -10.0, -10.0])
        self.assertEqual(out.shape, (1, 2))
        self.assertAlmostEqual(float(out[0, 0]), expected_d, places=4)
        self.assertAlmostEqual(float(out[0, 1]), 90.0, places=4)

        # Alias dimer_domain_twist produces identical values
        out2 = cvf.cv_of(traj, traj, {"cv_family": "dimer_domain_twist"})
        self.assertTrue(np.allclose(out, out2))

        # Segment compute stacks parent + seg
        seg_out = cvf.compute(traj, traj, traj, cfg)
        self.assertEqual(seg_out.shape, (2, 2))
        self.assertTrue(np.allclose(seg_out[0], out[0]))

    def test_ctd_aligned_rmsd_and_domain_bend(self):
        t1 = _make_synthetic_dimer(
            [10, 0, 0], [0, 10, 10], [0, 0, 0], [0, 0, 10], [-5, 0, 0], [-5, 0, 10]
        )
        # Pure global translation preserves CTD-aligned RMSD = 0 and domain bend = 0
        t2 = md.Trajectory(t1.xyz + np.array([[[2.5, -1.0, 0.8]]], dtype=np.float32), t1.topology)
        rmsd = cvf.compute_ctd_aligned_rmsd(t2, t1, "name CA and resSeq 618 to 698")
        bend = cvf.compute_max_domain_bend(t2, t1)
        self.assertAlmostEqual(float(rmsd[0]), 0.0, places=4)
        self.assertAlmostEqual(float(bend[0]), 0.0, places=4)

    def test_custom_module_function_cv_hook(self):
        mod = types.ModuleType("_cw_dummy_cv_mod")
        mod.my_cv = lambda traj, ref, cfg: np.column_stack(
            (np.full(traj.n_frames, 3.5), np.full(traj.n_frames, 7.25))
        )
        sys.modules["_cw_dummy_cv_mod"] = mod
        try:
            t1 = _make_synthetic_dimer(
                [10, 0, 0], [0, 10, 10], [0, 0, 0], [0, 0, 10], [-5, 0, 0], [-5, 0, 10]
            )
            vals = cvf.cv_of(t1, t1, {"cv_family": "_cw_dummy_cv_mod:my_cv"})
            self.assertTrue(np.allclose(vals, [[3.5, 7.25]]))
            seg = cvf.compute(t1, t1, t1, {"cv_family": "_cw_dummy_cv_mod:my_cv"})
            self.assertEqual(seg.shape, (2, 2))
        finally:
            sys.modules.pop("_cw_dummy_cv_mod", None)


if __name__ == "__main__":
    unittest.main()
