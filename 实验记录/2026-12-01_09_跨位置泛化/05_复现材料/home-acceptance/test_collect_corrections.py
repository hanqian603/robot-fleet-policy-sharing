from contextlib import redirect_stderr
from io import StringIO
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

import collect_corrections as collector


class DrawerStation:
    handle = np.array([.0028, .1016, .1104])

    def __init__(self, teacher_succeeds):
        self.teacher_succeeds = teacher_succeeds
        self.commands = []
        self.opening = 0.
        self.env = self
        self.sim = SimpleNamespace(data=self)

    def reset(self, seed):
        self.commands.clear()
        return self.observation()

    def observation(self):
        return {"robot0_gripper_qpos": np.array([-.045, .045]), "step": len(self.commands)}

    def step(self, action):
        self.commands.append(np.asarray(action))
        if self.teacher_succeeds and action[0] == .45:
            self.opening = .13
        return self.observation(), 0., self.check_success(), {}

    def check_success(self):
        return self.opening >= .10

    def get_sim_state(self):
        return [len(self.commands), self.opening]

    def get_joint_qpos(self, name):
        return -self.opening

    def get_body_xpos(self, name):
        return np.array([0., self.opening, 0.])

    def get_site_xpos(self, name):
        gap = .105 if len(self.commands) >= collector.WARMUP_STEPS + 6 else .2
        return self.handle + [0., gap, 0.]

    def get_site_xmat(self, name):
        return np.eye(3)


class CorrectionCollectorTest(unittest.TestCase):
    def test_drawer_handoff_comes_before_closing_or_pulling(self):
        near = collector.GraspState(.060, 0., 0., 1., 1., 0.)
        self.assertEqual(collector.handoff_reason(1, 'near_grasp', 21, near, False, False, False),
                         'drawer_handle_proximity')
        closing = collector.GraspState(.105, 0., 0., 1., 1., 0.)
        self.assertEqual(collector.handoff_reason(1, 'near_grasp', 21, closing, True, False, False),
                         'drawer_pre_close')
        pulled = collector.GraspState(.039, 0., .033, 1., 1., 0.)
        self.assertIsNone(collector.handoff_reason(1, 'near_grasp', 21, pulled, True, False, False))

    def test_bottle_handoff_uses_preclose_and_recoverable_fallback(self):
        neck = collector.GraspState(.040, .035, 0., .99, .3, .02)
        earlier = collector.GraspState(.115, .095, 0., .99, .3, .02)
        tipped = collector.GraspState(.040, .035, 0., .75, .3, .02)
        self.assertEqual(collector.handoff_reason(4, 'near_grasp', 20, neck, True, False, False),
                         'bottle_pre_close')
        self.assertEqual(collector.handoff_reason(4, 'near_grasp', 20, earlier, True, False, False),
                         'bottle_early_pre_close')
        self.assertIsNone(collector.handoff_reason(4, 'near_grasp', 20, tipped, True, False, True))
        self.assertEqual(collector.handoff_reason(4, 'stalled', 32, earlier, False, True, True),
                         'bottle_stalled_approach')

    def test_atomic_file_preserves_only_supplied_native_teacher_rows(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        row = (image, image, np.arange(8), np.arange(7))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'correction-65000.h5'
            collector.write_demo(path, [row], {'success': 1, 'state_format': 'libero_goal'})
            self.assertEqual(list(path.parent.iterdir()), [path])
            with h5py.File(path) as file:
                self.assertEqual(set(file.keys()), {'front', 'wrist', 'proprio', 'action'})
                np.testing.assert_array_equal(file['action'][:], [row[3]])
                self.assertEqual(file.attrs['state_format'], 'libero_goal')

    def test_frozen_main_seeds_are_rejected(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            collector.parse_args(['--task', '1', '--layout', 'moving_table', '--start', '63999',
                                  '--attempts', '2', '--count', '1', '--out', 'unused'])

    def test_resume_recovers_atomic_file_after_an_incomplete_csv_row(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            args = collector.parse_args(['--task', '1', '--layout', 'fixed_table', '--start', '65000',
                                         '--attempts', '3', '--count', '2', '--out', str(out)])
            attrs = dict(task='drawer', station=1, layout=args.layout, phase=args.phase, seed=65001,
                         checkpoint=str(args.checkpoint), outcome='recovered', simulator_success=1,
                         teacher_steps=1, success=1, state_format='libero_goal')
            report = out / 'attempts.csv'
            with report.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, collector.FIELDS)
                writer.writeheader()
                writer.writerow(dict(task=1, layout=args.layout, phase=args.phase, seed=65000,
                                     checkpoint=str(args.checkpoint), outcome='no_handoff', simulator_success=0))
                stream.write('1,fixed_table,65001,near_gr\r\n')
            collector.write_demo(out / 'correction-65001.h5', [(np.zeros(1),) * 4], attrs)
            with report.open('a+b') as raw:
                rows, orphan = collector.resume_attempts(raw, args, 'drawer')
            self.assertEqual([row['seed'] for row in rows], ['65000'])
            self.assertEqual(orphan['seed'], 65001)
            self.assertEqual(orphan['file'], 'correction-65001.h5')
            written = report.read_bytes()
            self.assertNotIn(b'1,fixed_table,65001,near_gr', written)
            self.assertTrue(written.endswith(b'\n'))

    def test_teacher_takes_over_before_policy_close_and_only_success_is_kept(self):
        policies = [np.r_[np.zeros(6), -1.]] * 6 + [np.r_[np.zeros(6), 1.]]
        teacher_action = np.array([.45, 0., 0., 0., 0., 0., 1.])

        def scripted_episode(env, task, seed, *, record, compact, encode_state, observation, bottle_alignment):
            self.assertEqual(observation['step'], collector.WARMUP_STEPS + 6)
            _, _, done, _ = env.step(teacher_action)
            return done, [(None, None, None, teacher_action)], []

        for teacher_succeeds in (False, True):
            with self.subTest(teacher_succeeds=teacher_succeeds):
                station = DrawerStation(teacher_succeeds)
                result, rows = collector.collect(
                    station, 1, 'drawer', None, 65000, 'near_grasp',
                    lambda *_: policies, scripted_episode,
                    lambda *_: [(None, np.eye(3))] * 2, None,
                )
                self.assertEqual(result['handoff_reason'], 'drawer_pre_close')
                self.assertEqual(result['simulator_success'], int(teacher_succeeds))
                self.assertEqual(result['teacher_steps'], 1)
                self.assertNotEqual(result['state_sha256'], result['handoff_state_sha256'])
                self.assertEqual(result['teacher_first_close_step'], 1)
                self.assertEqual(result['final_drawer_open_m'], .13 if teacher_succeeds else 0.)
                self.assertEqual(len(rows), int(teacher_succeeds))
                np.testing.assert_array_equal(station.commands[-1], teacher_action)
                self.assertTrue(all(action[-1] == -1 for action in station.commands[:-1]))


if __name__ == '__main__':
    unittest.main()
