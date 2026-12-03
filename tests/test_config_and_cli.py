"""Unit tests for config.xml/config.json I/O, Hsp90 assembly, CLI dispatch, and last-frame merge."""

import os
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

import h5py
import mdtraj as md
import numpy as np

from cryoweight.cli import main as cli_main
from cryoweight.config import assemble, configio, new_system
from cryoweight.we.merge import merge_westpa_last_frames

HERE = Path(__file__).resolve().parent


class TestConfigAssembleCliAndMerge(unittest.TestCase):
    def test_json_and_xml_config_roundtrip(self):
        tmp = tempfile.mkdtemp(prefix="cw_cfg_")
        try:
            sample = {"project": "demo", "n": 4, "flag": True, "vals": [1.0, 2.0]}
            jp = Path(tmp) / "c.json"
            xp = Path(tmp) / "c.xml"
            configio.write_config(jp, sample)
            configio.write_config(xp, sample)
            self.assertEqual(configio.read_config(jp), sample)
            self.assertEqual(configio.read_config(xp), sample)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_hsp90_json_system_assembles_cleanly(self):
        tmp = tempfile.mkdtemp(prefix="cw_hsp90_asm_")
        try:
            written = assemble.assemble("hsp90", tmp, stage_data=False)
            self.assertTrue(written)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "config.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "WE_files", "west.cfg")))
            self.assertTrue(
                os.path.isfile(os.path.join(tmp, "WE_files", "common_files", "seg_config.json"))
            )
            self.assertTrue(
                os.path.isfile(os.path.join(tmp, "WE_files", "westpa_scripts", "runseg.sh"))
            )
            # Hsp90 override runseg.sh does not require folded.pdb
            runseg_txt = Path(tmp, "WE_files", "westpa_scripts", "runseg.sh").read_text()
            self.assertNotIn("folded.pdb", runseg_txt)
            # Zero __pycache__ inside assembled tree
            for _, dnames, fnames in os.walk(tmp):
                self.assertNotIn("__pycache__", dnames)
                self.assertFalse(any(f.endswith(".pyc") for f in fnames))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_new_system_scaffolds_experimental_json(self):
        tmp = tempfile.mkdtemp(prefix="cw_newsys_")
        try:
            pdb = Path(tmp) / "open.pdb"
            pdb.write_text("END\n")
            args = new_system.build_parser().parse_args(
                [
                    "--name",
                    "my_dimer",
                    "--likelihood",
                    "experimental_cryoem",
                    "--input-pdb",
                    str(pdb),
                    "--solvent",
                    "implicit",
                    "--cv",
                    "dimer_domain_twist",
                    "--marginalize-c2",
                ]
            )
            new_system.validate_inputs(args)
            cfg = new_system.scaffold(args)
            self.assertEqual(cfg["likelihood"], "experimental_cryoem")
            self.assertTrue(cfg["cryojax"]["marginalize_c2"])
            self.assertEqual(cfg["cv"]["family"], "dimer_domain_twist")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cli_assemble_subcommand(self):
        tmp = tempfile.mkdtemp(prefix="cw_cli_")
        try:
            cli_main.main(["assemble", "--system", "chignolin", "--dest", tmp])
            self.assertTrue(os.path.isfile(os.path.join(tmp, "scripts", "reweight_config.json")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_merge_westpa_last_frames_handles_dir_and_tar(self):
        model_pdb = HERE / "testdata" / "model_chignolin.pdb"
        model_dcd = HERE / "testdata" / "model_chignolin.dcd"
        traj = md.load(str(model_dcd), top=str(model_pdb))

        tmp = tempfile.mkdtemp(prefix="cw_merge_h5_")
        try:
            run_dir = Path(tmp) / "run1"
            (run_dir / "traj_segs" / "000001" / "000000").mkdir(parents=True)
            (run_dir / "traj_segs" / "000001" / "000001").mkdir(parents=True)
            traj[0:2].save_dcd(str(run_dir / "traj_segs" / "000001" / "000000" / "seg.dcd"))
            traj[2:4].save_dcd(str(run_dir / "traj_segs" / "000001" / "000001" / "seg.dcd"))

            # Iteration 2 stored as a tar archive
            it2_dir = run_dir / "traj_segs" / "000002"
            (it2_dir / "000000").mkdir(parents=True)
            traj[4:6].save_dcd(str(it2_dir / "000000" / "seg.dcd"))
            with tarfile.open(run_dir / "traj_segs" / "000002.tar", "w") as tf:
                tf.add(it2_dir, arcname="000002")
            shutil.rmtree(it2_dir)

            dt = np.dtype([("weight", "<f8")])
            with h5py.File(run_dir / "west.h5", "w") as h5:
                h5.attrs["west_current_iteration"] = 3
                g1 = h5.create_group("iterations/iter_00000001")
                g1.create_dataset("seg_index", data=np.array([(0.4,), (0.6,)], dtype=dt))
                g1.create_dataset("pcoord", data=np.array([[[1.0, 2.0], [1.5, 2.5]], [[3.0, 4.0], [3.5, 4.5]]]))
                g2 = h5.create_group("iterations/iter_00000002")
                g2.create_dataset("seg_index", data=np.array([(1.0,)], dtype=dt))
                g2.create_dataset("pcoord", data=np.array([[[5.0, 6.0], [5.5, 6.5]]]))

            summary = merge_westpa_last_frames(run_dir, model_pdb, seg_duration_us=0.0001)
            self.assertEqual(summary["n_we_iterations"], 2)
            self.assertEqual(summary["total_segments"], 3)
            self.assertEqual(summary["merged_frames"], 3)
            weights = np.load(run_dir / "merged_WE" / "we_weights.npy")
            self.assertTrue(np.allclose(weights, [0.4, 0.6, 1.0]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
