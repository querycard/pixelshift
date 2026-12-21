import unittest
import numpy as np
from game import PlayerPhysics, make_arena_layout, compute_sdf
from game.sdf import _build_sdf, _reference_edt_2d
from game.animation import pose


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.engine = PlayerPhysics(make_arena_layout(60, 80))
        self.p = self.engine.spawn_player()
        self.flat = compute_sdf(np.indices((60, 80))[0] >= 42)

    def test_distance_matches_reference(self):
        rng = np.random.default_rng(23)
        for size in [(30, 40), (60, 80), (120, 160)]:
            for density in (0, .01, .5, .9, 1):
                mask = rng.random(size) < density
                np.testing.assert_array_equal(compute_sdf(mask), _build_sdf(mask, _reference_edt_2d))

    def test_cache_isolation(self):
        mask = np.eye(8, dtype=bool)
        compute_sdf(mask)[:] = 42
        self.assertLess(compute_sdf(mask)[0, 0], 0)
        mask[0, 0] = False
        self.assertGreater(compute_sdf(mask)[0, 0], 0)

    def test_buffered_landing(self):
        p = self.p
        p.y, p.vy = 40.4, 10
        self.engine.step(p, self.flat, 1/60, 0, True)
        self.assertTrue(p.grounded)
        self.assertGreater(p.landing, 0)
        self.engine.step(p, self.flat, 1/60, 0, False)
        self.assertLess(p.vy, 0)
        self.assertFalse(p.grounded)
        self.assertEqual(p.jump_buffer, 0)

    def test_expired_jump(self):
        self.p.y = 35
        for i in range(50):
            self.engine.step(self.p, self.flat, 1/60, 0, i == 0)
        self.assertTrue(self.p.grounded)
        self.assertEqual(self.p.jump_buffer, 0)

    def test_ramp_both_directions(self):
        y, x = np.indices((60, 80))
        ramp = compute_sdf(y >= 42 - np.clip((x - 15)//3, 0, 8))
        for direction in [1, -1]:
            for _ in range(150):
                self.engine.step(self.p, ramp, 1/60, direction, False)
            if direction == 1:
                self.assertLess(self.p.y, 34)
            else:
                self.assertAlmostEqual(self.p.y, 40.5, delta=.2)

    def test_pose(self):
        self.assertGreater(pose('jump', 0, 0, False)[1], 1)
        self.assertLess(pose('idle', 0, .14, False)[1], 1)
