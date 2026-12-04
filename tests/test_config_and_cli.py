"""Unit tests for config I/O, assembly, CLI dispatch, bug-fix regressions, and real examples."""

import io
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import types
import unittest
from unittest import mock

import h5py
import mdtraj as md
import numpy as np
import torch

from cryoweight.cli import main as cli_main
from cryoweight.config import assemble, configio, new_system
from cryoweight.likelihood import cryoER_core
from cryoweight.pipeline import driver
from cryoweight.we import runner
from cryoweight.we.merge import merge_westpa_last_frames

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


class TestConfigAssembleCliAndMerge(unittest.TestCase):
    def test_json_and_xml_config_roundtrip_including_bool_and_empty_dict(self):
        tmp = tempfile.mkdtemp(prefix="cw_cfg_")
        try:
            sample = {
                "project": "demo",
                "n": 4,
                "flag_true": True,
                "flag_false": False,
                "vals": [1.0, 2.0],
                "empty_map": {},
            }
            jp = Path(tmp) / "c.json"
            xp = Path(tmp) / "c.xml"
            configio.write_config(jp, sample)
            configio.write_config(xp, sample)
            self.assertEqual(configio.read_config(jp), sample)
            self.assertEqual(configio.read_config(xp), sample)

            # Case-insensitive boolean XML parsing
            xp_case = Path(tmp) / "case.xml"
            xp_case.write_text(
                '<?xml version="1.0"?>\n<cryoweight>\n'
                '  <a type="bool">True</a>\n'
                '  <b type="bool"> FALSE </b>\n'
                "</cryoweight>\n",
                encoding="utf-8",
            )
            parsed = configio.read_xml(xp_case)
            self.assertIs(parsed["a"], True)
            self.assertIs(parsed["b"], False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_hsp90_homodimer_json_system_assembles_cleanly(self):
        tmp = tempfile.mkdtemp(prefix="cw_hsp90_asm_")
        try:
            written = assemble.assemble("hsp90_homodimer", tmp, stage_data=False)
            self.assertTrue(written)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "config.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "WE_files", "west.cfg")))
            self.assertTrue(
                os.path.isfile(os.path.join(tmp, "WE_files", "common_files", "seg_config.json"))
            )
            self.assertTrue(
                os.path.isfile(os.path.join(tmp, "WE_files", "westpa_scripts", "runseg.sh"))
            )
            for _, dnames, fnames in os.walk(tmp):
                self.assertNotIn("__pycache__", dnames)
                self.assertFalse(any(f.endswith(".pyc") for f in fnames))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_all_four_real_examples_have_we_files_and_100_prior_frames(self):
        expected = {
            "chignolin": ("config.xml", "init_MD/chignolin.dcd", "data/topology_explicit.pdb"),
            "ntl9": ("config.xml", "init_MD/ntl9.dcd", "data/topology_closed.pdb"),
            "adk": ("config.xml", "init_MD/adk.dcd", "data/topology_explicit.pdb"),
            "hsp90_homodimer": ("config.json", "init_MD/hsp90.dcd", "data/open.pdb"),
        }
        for name, (cfg_name, prior_dcd, top_rel) in expected.items():
            ex = REPO / "examples" / name
            self.assertTrue((ex / cfg_name).is_file(), f"missing {name}/{cfg_name}")
            self.assertTrue((ex / "run.sh").is_file(), f"missing {name}/run.sh")
            self.assertTrue((ex / "submit.sh").is_file(), f"missing {name}/submit.sh")
            self.assertTrue((ex / "README.md").is_file(), f"missing {name}/README.md")
            self.assertTrue((ex / "WE_files" / "west.cfg").is_file(), f"missing {name}/WE_files/west.cfg")
            self.assertTrue((ex / "WE_files" / "common_files" / "bstate.pdb").is_file())
            self.assertTrue((ex / "WE_files" / "westpa_scripts" / "runseg.sh").is_file())
            traj = md.load(str(ex / prior_dcd), top=str(ex / top_rel))
            self.assertEqual(traj.n_frames, 100, f"{name} prior should contain 100 frames")

    def test_new_system_scaffolds_experimental_and_synthetic_with_dest_and_flags(self):
        tmp = tempfile.mkdtemp(prefix="cw_newsys_")
        try:
            pdb = Path(tmp) / "open.pdb"
            pdb.write_text("END\n")
            args = new_system.build_parser().parse_args(
                [
                    "--name",
                    "my_dimer",
                    "--dest",
                    tmp,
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

            # Synthetic: independent ff_solvent, likelihood=cv, tau-ps clamping, --dest
            out_dir = Path(tmp) / "out_syn"
            new_system.main(
                [
                    "--name",
                    "mini",
                    "--dest",
                    str(out_dir),
                    "--likelihood",
                    "cv",
                    "--solvent",
                    "explicit",
                    "--input-pdb",
                    str(pdb),
                    "--topology-we",
                    str(pdb),
                    "--reference-pdb",
                    str(pdb),
                    "--ff-solvent",
                    "amber14/tip3pfb.xml",
                    "--tau-ps",
                    "1.0",
                ]
            )
            written = configio.read_xml(out_dir / "mini.xml")
            self.assertEqual(written["reweight_config"]["likelihood"], "cv")
            self.assertEqual(written["reweight_config"]["ff_main"], "amber14-all.xml")
            self.assertEqual(written["reweight_config"]["ff_solvent"], "amber14/tip3pfb.xml")
            self.assertEqual(written["seg_config"]["n_steps_per_segment"], 500)
            self.assertLessEqual(written["seg_config"]["dcd_report_interval"], 500)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cli_help_assemble_and_validate_corpus_equals(self):
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = cli_main.main(["--help"])
        self.assertEqual(rc, 0)
        help_out = buf.getvalue()
        for cmd in ("init", "iterate", "assemble", "validate", "new-system", "eval"):
            self.assertIn(cmd, help_out)

        tmp = tempfile.mkdtemp(prefix="cw_cli_")
        try:
            cli_main.main(["assemble", "--system", "chignolin", "--dest", tmp])
            self.assertTrue(os.path.isfile(os.path.join(tmp, "scripts", "reweight_config.json")))
            self.assertEqual(
                cli_main._normalize_validate_args(["--system", "chignolin", f"--corpus={tmp}"]),
                ["--system", "chignolin", f"--validate={tmp}"],
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_driver_subparser_preserves_parent_flags_and_positional_config(self):
        calls = []
        saved_init = driver.run_init_reweight_simulation
        saved_iter = driver.run_iterative_reweight_simulation
        try:
            driver.run_init_reweight_simulation = lambda: calls.append("init")
            driver.run_iterative_reweight_simulation = lambda n: calls.append(n)

            cfg_xml = str(REPO / "examples" / "chignolin" / "config.xml")
            driver.main([cfg_xml, "--sigma-strategy", "strict", "init"])
            self.assertEqual(calls, ["init"])
            self.assertEqual(driver.SIGMA_STRATEGY, "strict")

            calls.clear()
            driver.main([cfg_xml, "--range", "2", "3", "iterate"])
            self.assertEqual(calls, [2, 3])
        finally:
            driver.run_init_reweight_simulation = saved_init
            driver.run_iterative_reweight_simulation = saved_iter

    def test_driver_stage_we_files_copies_local_we_without_copying_data(self):
        tmp = tempfile.mkdtemp(prefix="cw_stage_we_")
        cwd = os.getcwd()
        try:
            shutil.copytree(REPO / "examples" / "chignolin" / "WE_files", Path(tmp) / "WE_files")
            (Path(tmp) / "data").mkdir()
            (Path(tmp) / "data" / "sentinel.bin").write_bytes(b"big-data")
            run1 = Path(tmp) / "run1"
            run1.mkdir()

            saved = (driver.CONFIG_SYSTEM, driver.CFG, driver.RAW_CFG)
            try:
                driver.CONFIG_SYSTEM = str(REPO / "examples" / "chignolin" / "config.xml")
                driver.RAW_CFG = assemble.load_raw(driver.CONFIG_SYSTEM)
                driver.CFG = assemble.load_cfg(driver.CONFIG_SYSTEM)
                os.chdir(tmp)
                driver._stage_we_files(str(run1))
            finally:
                os.chdir(cwd)
                driver.CONFIG_SYSTEM, driver.CFG, driver.RAW_CFG = saved

            self.assertTrue((run1 / "west.cfg").is_file())
            self.assertTrue((run1 / "common_files" / "bstate.pdb").is_file())
            self.assertFalse((run1 / "data").exists())
            self.assertFalse((run1 / "init_MD").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cryoer_core_add_ctf_false_runs_cleanly(self):
        tmp = tempfile.mkdtemp(prefix="cw_noctf_")
        try:
            top = str(HERE / "testdata" / "model_chignolin.pdb")
            dcd = str(HERE / "testdata" / "model_chignolin.dcd")
            rot_mats, ctfs, imgs = cryoER_core.make_synthetic_images(
                top_image=top,
                traj_image=dcd,
                outdir=tmp,
                n_pixel=16,
                pixel_size=2.0,
                sigma=1.5,
                snr=1.0,
                n_image_per_struc=1,
                add_ctf=False,
                defocus_min=0.027,
                defocus_max=0.09,
                device=torch.device("cpu"),
                batch_size=8,
            )
            self.assertEqual(imgs.shape[1:], (16, 16))
            self.assertTrue(np.allclose(ctfs, 1.0))
            self.assertEqual(rot_mats.shape[1:], (3, 3))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_runner_detect_n_gpus_fallback_and_capped_ssh_loop(self):
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("no nvidia-smi")):
            self.assertEqual(runner.detect_n_gpus(), 1)

        tmp = tempfile.mkdtemp(prefix="cw_runner_")
        recorded = []

        def fake_run(cmd, cwd=None, check=False, capture_output=False, text=False, **kw):
            recorded.append(list(cmd))
            joined = " ".join(cmd)
            if "sbatch" in joined:
                return types.SimpleNamespace(returncode=0, stdout="Submitted batch job 9999\n", stderr="")
            return types.SimpleNamespace(returncode=0, stdout="DONE\n", stderr="")

        try:
            runner.run_westpa(
                tmp,
                "run1",
                local=False,
                ssh_host="cluster",
                needs_init=False,
                run_fn=fake_run,
            )
            self.assertEqual(len(recorded), 2)
            self.assertIn("sbatch submit_WE.sh", " ".join(recorded[0]))
            self.assertIn("squeue -j 9999", " ".join(recorded[1]))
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

            it2_dir = run_dir / "traj_segs" / "000002"
            (it2_dir / "000000").mkdir(parents=True)
            traj[4:6].save_dcd(str(it2_dir / "000000" / "seg.dcd"))
            # Include an absolute symlink just like WESTPA runseg.sh does
            os.symlink(str(model_pdb), str(it2_dir / "000000" / "bstate.pdb"))
            with tarfile.open(run_dir / "traj_segs" / "000002.tar", "w") as tf:
                tf.add(it2_dir, arcname="000002")
            shutil.rmtree(it2_dir)

            dt = np.dtype([("weight", "<f8")])
            with h5py.File(run_dir / "west.h5", "w") as h5:
                h5.attrs["west_current_iteration"] = 3
                g1 = h5.create_group("iterations/iter_00000001")
                g1.create_dataset("seg_index", data=np.array([(0.4,), (0.6,)], dtype=dt))
                g1.create_dataset(
                    "pcoord", data=np.array([[[1.0, 2.0], [1.5, 2.5]], [[3.0, 4.0], [3.5, 4.5]]])
                )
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

    def test_readme_banner_has_uniform_line_widths(self):
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        start = readme.index("<pre>") + len("<pre>")
        end = readme.index("</pre>", start)
        rows = [line for line in readme[start:end].splitlines() if line]
        self.assertEqual(len(rows), 9)
        widths = {len(line) for line in rows}
        self.assertEqual(len(widths), 1, f"Non-uniform banner line widths: {[len(l) for l in rows]}")

    def test_single_unified_install_files(self):
        self.assertFalse((REPO / "environment_cryojax.yml").exists())
        for rel in ("install.sh", "README.md", "TUTORIAL.md", "examples/hsp90_homodimer/README.md"):
            txt = (REPO / rel).read_text(encoding="utf-8")
            self.assertNotIn("--with-cryojax", txt, rel)
            self.assertNotIn("cryoweight-cryojax", txt, rel)


if __name__ == "__main__":
    unittest.main()
