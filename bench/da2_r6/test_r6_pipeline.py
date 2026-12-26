"""Local regressions for R6 export, artifact identity and evaluation."""
import json
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import numpy as np
import eval_r6b
import r5_local_eval as ev
import r6_export as export
import model_pipeline as pipeline
import run_r5v2_full_eval as suite
from artifact_cache import ArtifactCache


class R6PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_stale_json_cannot_hide_missing_models(self):
        stale = self.root / 'scores.json'
        stale.write_text('{"old": true}')
        missing = self.root / 'missing'
        for fn, args in [
            (ev.run_legacy_long_q_fast, ('new', missing, missing)),
            (ev.run_sensor_q_fast, ('new', missing)),
            (ev.run_irregular_and_drift, ('new', missing, missing)),
            (ev.run_blind_r5, ('new', missing, missing)),
            (suite.run_fp32_legacy_suite, ('new', missing)),
            (suite.run_w8a16_hud_strobe_stress, ({'new': missing},)),
        ]:
            with self.subTest(fn=fn.__name__), self.assertRaises(FileNotFoundError):
                fn(*args, stale)

    def test_cache_tracks_inputs_options_and_output_content(self):
        result = self.root / 'scores.json'
        inputs = [self.root / n for n in ('a.bin', 'a.onnx', 'clip.npz', 'plan.json')]
        for f in inputs:
            f.write_bytes(b'A')

        def cache(frames=24):
            return ArtifactCache(result, 'test', inputs, frames=frames)
        cache().save_json({'score': 1})
        self.assertTrue(cache().valid())
        self.assertFalse(cache(12).valid())
        for f in inputs:
            f.write_bytes(b'B')
            self.assertFalse(cache().valid())
            f.write_bytes(b'A')
        self.assertEqual(cache().load_json(), {'score': 1})
        result.write_text('{}')
        self.assertIsNone(cache().load_json())
        self.assertFalse(cache().valid())
        cache().stamp.write_text('{')
        self.assertFalse(cache().valid())

    def test_blind_cache_uses_actual_data_and_request(self):
        result = self.root / 'result.json'
        model = self.root / 'model.bin'
        graph = self.root / 'model.onnx'
        clip = self.root / 'blind_r5--test.npz'
        metadata = clip.with_suffix('.json')
        for f in (model, graph, self.root / 'runner.so', self.root / 'libQnnHtp.so',
                  self.root / 'libQnnSystem.so', self.root / 'host/replay.so', self.root / 'h976/replay.so'):
            f.parent.mkdir(exist_ok=True)
            f.touch()
        np.savez(clip, rgb=np.zeros((2, 1, 1, 3)), ms=[0, 33], flow=[0], vis=[0])
        metadata.write_text('{"domain":"test","visible":1,"mean_flow":0}')

        def run(frames=2, fp=True):
            return ev.run_blind_r5('tag', model, graph, result, workers=1, max_frames=frames, want_fp=fp)
        with patch.multiple(ev, R4_DIR=self.root, BLIND_R5_DIR=self.root, QNN_LIB_DIR=self.root,
                            RUNNER_SO=self.root / 'runner.so'), \
                patch.object(ev, 'ProcessPoolExecutor') as pool, patch.object(ev, 'load_replay') as replay, \
                patch.object(ev, 'eval_player_replay', return_value={'stereo': 1}):
            pool.return_value.__enter__.return_value.map.return_value = [
                (clip.stem, None, np.zeros((2, 1, 1, 16)), None, None)]
            first = run()
            replay.side_effect = RuntimeError('recompute')
            self.assertEqual(first, run())
            pool.assert_called_once()
            for opts in ({'frames': 1}, {'fp': False}):
                with self.assertRaisesRegex(RuntimeError, 'recompute'):
                    run(**opts)
            for file in (model, graph, clip, metadata):
                original = file.read_bytes()
                file.write_bytes(original + b'!')
                with self.assertRaisesRegex(RuntimeError, 'recompute'):
                    run()
                file.write_bytes(original)
            model.unlink()
            with self.assertRaises(FileNotFoundError):
                run()
            model.touch()
            clip.unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'clips'):
                run()

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'training probe test requires CPU PyTorch')
    def test_training_saves_distinct_probes_and_leaves_best_weights_active(self):
        import torch
        from safetensors.torch import save_file
        from r6_probe import save_checkpoint_probes

        # Tiny deterministic modules keep the real checkpoint loader and recurrent loop.
        class Backbone(torch.nn.Module):
            k_l2norm_layers = ()
            enable_cross_frame = False

            def __init__(self):
                super().__init__()
                self.da2 = torch.nn.Linear(1, 1, bias=False)

            def trainable_weight_dict(self):
                return self.da2.state_dict()

            def set_qat(self, *flags):
                self.qat = any(flags)

            def forward_frames(self, im, state_in):
                d = im[:, 0] + self.da2.weight
                return d, d, d

        class Head(torch.nn.Linear):
            def set_qat(self, *flags):
                self.qat = any(flags)

            def encode_obs(self, f, g, obs):
                return f, g

            def step_one(self, z, a, d, state):
                return d + self.weight, state + self.weight

        bb, head = Backbone(), Head(1, 1, bias=False)
        folders = [self.root / 'pre_qat', self.root]
        for i, folder in enumerate(folders, 1):
            folder.mkdir(exist_ok=True)
            save_file({'weight': torch.tensor([[float(i)]])}, str(folder / 'backbone.safetensors'))
            save_file({'weight': torch.tensor([[float(2*i)]])}, str(folder / 'head.safetensors'))
        save_checkpoint_probes(self.root, bb, head, np.zeros((10, 294, 518, 3), np.uint8))
        for i, folder in enumerate(folders, 1):
            probe = export.load_probe(folder)
            self.assertEqual(probe['depth'][0, 0, 0], 3*i)
            self.assertEqual(probe['state'][0, 0, 0, 0], 2*i)
            self.assertEqual(probe['state'][6, 0, 0, 0], 2*i)
        self.assertFalse(bb.qat or head.qat)
        self.assertEqual((bb.da2.weight.item(), head.weight.item()), (2, 4))

    def test_probe_required_even_with_existing_graph(self):
        (self.root / 'da2_r1_518.onnx').write_bytes(b'old')
        (self.root / 'config.json').write_text('{}')
        with self.assertRaisesRegex(FileNotFoundError, 'probe.npz'):
            export.export_r6(self.root)
        np.savez(self.root / 'probe.npz', rgb=[], depth=[], state=[], ms=[])
        with self.assertRaises(ValueError):
            export.load_probe(self.root)

    def test_probe_checks_all_ten_frames_and_state(self):
        probe = dict(ms=np.arange(10), rgb=np.zeros((10, 1, 1, 3), np.uint8),
                     depth=np.zeros((10, 1, 1)), state=np.zeros((10, 16, 21, 37)))
        depth = np.zeros((1, 1, 1, 1))
        state = np.zeros((1, 16, 21, 37))
        sess = Mock()
        sess.run.return_value = (depth, state)
        self.assertEqual(export.verify_parity(sess, probe)['torch_max'], [0, 0])
        self.assertEqual(sess.run.call_count, 10)
        for bad in (0.01, float('nan')):
            sess.run.side_effect = [(depth, state)] * 9 + [(depth, state + bad)]
            with self.assertRaises(ValueError):
                export.verify_parity(sess, probe)

    def test_r5_rebuilds_existing_graph_on_weights_change(self):
        for filename in ('backbone.safetensors', 'head.safetensors', 'config.json', 'da2_r1_518.onnx',
                         'memory.onnx', 'onnx.json', 'base.onnx'):
            (self.root / filename).touch()
        with patch.object(pipeline, 'RC_DIR', self.root), \
                patch.object(pipeline.r5_export, 'BASE_ONNX', self.root / 'base.onnx'), \
                patch.object(pipeline.r5_export, 'export_and_verify') as export_graph:
            pipeline.export_r5_candidate(self.root)
            pipeline.export_r5_candidate(self.root)
            export_graph.assert_called_once()
            (self.root / 'backbone.safetensors').write_bytes(b'changed')
            pipeline.export_r5_candidate(self.root)
            self.assertEqual(export_graph.call_count, 2)

    def test_r6b_uses_selected_r6a_baseline(self):
        archive = self.root / 'eval_r6a'
        archive.mkdir()
        with patch.object(eval_r6b, 'R6_DIR', self.root):
            (archive / 'R6A_qat2000_blind_r5.json').touch()
            self.assertEqual(eval_r6b.r6a_result('long_q'), archive / 'R6A_qat2000_long_q.json')
            (archive / 'R6A_preqat1400_blind_r5.json').touch()
            with self.assertRaises(FileNotFoundError):
                eval_r6b.r6a_result('long_q')
            (archive / 'winner.json').write_text('{"tag":"R6A_preqat1400"}')
            self.assertEqual(eval_r6b.r6a_result('sensorq'), archive / 'R6A_preqat1400_sensorq.json')

    def test_r6b_still_supports_single_checkpoint(self):
        (self.root / 'backbone.safetensors').touch()
        (self.root / 'config.json').write_text('{"mode":"r6b"}')
        with patch('sys.argv', ['eval_r6b.py', '--run-dir', str(self.root)]), \
                patch.object(pipeline, 'export_candidate', return_value='onnx'), \
                patch.object(pipeline, 'compile_candidate', return_value='bin'):
            self.assertEqual(pipeline.prepare_candidates('R6_B'), [('R6B_qat', 'bin', 'onnx')])

    def test_clean_r6a_run_exports_both_then_builds_and_invalidates(self):
        clips = self.root / 'clips'
        clips.mkdir()
        (clips / 'video.npz').write_bytes(b'clip')
        template = self.root / 'colab_m1_1224/diverse/u1/qnn'
        template.mkdir(parents=True)
        for f in ['io.yaml', 'htp.json']:
            (template / f).touch()
        lib = self.root / 'lib'
        lib.mkdir()
        for f in ['libQnnHtp.so', 'libQnnHtpNetRunExtensions.so']:
            (lib / f).touch()
        base = self.root / 'base.onnx'
        base.touch()
        for folder, step in [(self.root, 1800), (self.root / 'pre_qat', 1400)]:
            folder.mkdir(exist_ok=True)
            (folder / 'config.json').write_text('{"mode":"r6a"}')
            (folder / 'best_dev.json').write_text(json.dumps({'step': step}))
            for name in ['probe.npz', 'backbone.safetensors', 'head.safetensors']:
                (folder / name).touch()
        calls = []

        def fake_export(folder, smooth_v):
            self.assertTrue(smooth_v)
            calls.append(('export', folder))
            (folder / 'da2_r1_518.onnx').write_bytes((folder / 'head.safetensors').read_bytes() + b'model')
            (folder / 'onnx.json').write_text('{}')

        def fake_build(model, out, data, extra_flags, max_calib):
            self.assertEqual((data, extra_flags, max_calib), (clips, ('--use_per_channel_quantization',), 160))
            self.assertTrue(model.is_file())
            calls.append(('build', model.parent))
            out.mkdir(exist_ok=True)
            for f in ['da2_r1_518_htp_v69.bin', 'context.json', 'meta.json']:
                (out / f).touch()

        with patch('sys.argv', ['eval_r6a.py', '--run-dir', str(self.root)]), \
                patch.multiple(pipeline, ROOT=self.root, CALIB_DIR=clips), \
                patch.multiple(export, BASE_ONNX=base, export_r6=fake_export), \
                patch.multiple(ev, QNN_LIB_DIR=lib, build_r5_qnn_context=fake_build), \
                patch('shutil.which', return_value=str(base)):
            cands = pipeline.prepare_candidates('R6_A')
            self.assertEqual([t for t, _, _ in cands], [f'R6A_{name}{step}' for name, step in [('preqat', 1400), ('qat', 1800)]])
            self.assertEqual([call[0] for call in calls], ['export', 'export', 'build', 'build'])
            calls.clear()
            pipeline.prepare_candidates('R6_A')
            self.assertEqual(calls, [])
            (self.root / 'head.safetensors').write_bytes(b'updated')
            pipeline.prepare_candidates('R6_A')
            self.assertEqual(calls, [('export', self.root), ('build', self.root)])
            (self.root / 'pre_qat/probe.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                pipeline.prepare_candidates('R6_A')


if __name__ == '__main__':
    unittest.main()
