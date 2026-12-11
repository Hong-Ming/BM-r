"""Benchmark protocol checks with synthetic margins and a solver-free rank lift."""
from concurrent.futures import Future
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_paper as paper
import bench_ipopt_timing as timing
from bench_ipopt_timing import PRESETS
from bmr import bm_l2
from bmr.utils import check_inputs, get_arguments, pgd_l2, pgd_linf

import numpy as np


class PaperProtocol(TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.W = [rng.normal(size=(3, 4)), rng.normal(size=(10, 3))]
        self.b = [np.array([1., -.1, .3]), rng.normal(size=10)]
        self.image = np.array([0., .2, .9, 1.])
        self.args = SimpleNamespace(mode="bm", pgd_protocol="repository", workers=1, seed=3,
                                    ipopt_options={}, warm_start_duals=False, no_early_stop=False,
                                    preset="default", diag_prefix=None, fallback_preset=None, skip_attacked=True, certify=list(range(1, 10)), class_workers=1)

    def test_targets_and_projection(self):
        seeds = range(1, 10)
        for norm, pgd in (("l2", pgd_l2), ("linf", pgd_linf)):
            for protocol in ("repository", "fast"):
                best, margins = paper.attacks(self.W, self.b, self.image, 7, .13, norm, seeds, protocol)
                for j, (point, margin) in enumerate(zip(best, margins), 1):
                    w, b, c, image, p = get_arguments(self.W, self.b, self.image[:, None], [7], 0, j)
                    self.assertAlmostEqual(c @ np.maximum(w[0] @ point+b[0], 0) + p["Offset"], margin)
                    self.assertTrue(np.all((point >= 0) & (point <= 1)))
                    self.assertLessEqual(np.linalg.norm(point-image, 2 if norm == "l2" else np.inf), .13+1e-12)
                    if protocol == "repository":
                        _, scalar, _ = pgd(w, b, c, image, .13, dict(p, Display=False, Seed=j))
                        self.assertAlmostEqual(margin, scalar, places=8)

    def test_screening_and_tightness(self):
        points = np.tile(self.image, (9, 1))
        margins = np.ones(9)
        def solve(solver, W, b, image, label, offset, radius, params):
            self.assertEqual(params["InitU0"].shape, (7,))
            return dict(status=0, lb=0 if offset == 3 else 1, bm=1., epsilon_gap=0., epsilon_feas=0.,
                        ranks=[3], iters=[5])

        def run():
            return paper.run_image((0, self.image, 7), model="toy", W=self.W, b=self.b, radius=.1,
                                   norm="l2", args=self.args)

        with patch.object(paper, "attacks", return_value=(points, margins)), \
             patch.object(paper, "solve_class", side_effect=solve) as bm, \
             patch.object(paper, "get_bound_l2", return_value=(np.ones(7), np.zeros(7))) as bounds:
            self.args.mode = "bm_full"
            margins[-1] = -1
            self.assertEqual(run()["status"], "not_robust")
            bm.assert_not_called()
            bounds.assert_not_called()
            self.args.skip_attacked = False
            self.args.certify = [1, 2]
            bm.reset_mock()
            self.assertEqual(run()["status"], "not_robust")
            self.assertEqual(bm.call_count, 2)
            margins[-1] = 1
            self.assertEqual(run()["status"], "unknown")
            self.args.skip_attacked = True
            self.args.certify = list(range(1, 10))
            bm.reset_mock()
            bounds.reset_mock()
            margins[-1] = 0
            self.assertEqual(run()["status"], "unknown")
            self.assertEqual(bm.call_count, 3)
            bounds.assert_called_once()
            self.args.no_early_stop = True
            bm.reset_mock()
            self.assertEqual(run()["status"], "unknown")
            self.assertEqual(bm.call_count, 9)
            self.args.mode = "tightness"
            self.args.no_early_stop = False
            margins[-1] = -1
            bm.reset_mock()
            image = run()
            self.assertEqual(bm.call_count, 18)
            summary = paper.summarize([image], True)
            self.assertAlmostEqual(summary["mean_bm_full_lb"], 8/9)
            self.assertAlmostEqual(summary["mean_pgd"], 7/9)


    def test_early_stop_finishes_launched_batch(self):
        def submit(pool, worker, targets):
            futures = []
            for target in targets:
                future = Future()
                future.set_result(dict(status=0, lb=float(target), bm=1., epsilon_gap=0., epsilon_feas=0.))
                futures.append(future)
            return futures

        with patch.object(paper, "submit_single_threaded", side_effect=submit) as launch:
            results = list(paper.class_results([1, 0, 2, 3], 2, early_stop=True))
        self.assertEqual([row["lb"] for row in results], [1., 0.])
        launch.assert_called_once()


class StaircaseFallback(TestCase):
    def test_policy_defaults_and_overrides(self):
        args = ([], [], [1.], [.5], .1)
        p = check_inputs(*args)[5]
        self.assertEqual(p["Preset"], "monotone_warm_lift")
        self.assertEqual(p["FallbackPreset"], "adaptive_loqo")
        self.assertEqual(p["LiftIpoptOptions"], {})
        self.assertTrue(p["WarmStartDuals"])
        self.assertEqual(p["IpoptOptions"], {"mu_strategy": "monotone", "mu_init": .001})
        p = check_inputs(*args, dict(Preset="default", FallbackPreset=None, IpoptOptions={"tol": 1e-5}))[5]
        self.assertFalse(p["WarmStartDuals"])
        self.assertIsNone(p["FallbackPreset"])
        self.assertEqual(p["IpoptOptions"], {"mu_strategy": "adaptive", "tol": 1e-5})

    def test_gentle_lift_overrides(self):
        args = ([], [], [1.], [.5], .1)
        p = check_inputs(*args, dict(Preset="monotone_gentle_lift",
                                     IpoptOptions={"perturb_inc_fact": 3.0},
                                     LiftIpoptOptions={"tol": 1e-7}))[5]
        self.assertEqual(p["IpoptOptions"], dict(mu_strategy="monotone", mu_init=1e-3,
                                                 perturb_inc_fact=3.0, perturb_inc_fact_first=2.0))
        self.assertEqual(p["LiftIpoptOptions"], {"mu_init": 1e-5, "tol": 1e-7})
        p = check_inputs(*args, dict(Preset="monotone_gentle_lift", LiftIpoptOptions={"mu_init": 2e-5}))[5]
        self.assertEqual(p["LiftIpoptOptions"], {"mu_init": 2e-5})

    def test_retry_factors_options_and_winner(self):
        params = dict(Preset="monotone_gentle_lift", StartSearchRank=2, MaxSearchRank=2, Display=False,
                      UB=[1., 1.], LB=[0., 0.], InitU0=[.2, .2],
                      LiftIpoptOptions={"warm_start_bound_push": 1e-9})
        for retry_obj in (-100., 100.):
            calls = []
            def solve(model, x, options, debug, warm):
                calls.append((x.copy(), options, warm))
                # Mutate the input to verify the retry has an independent starting point.
                x[0] = len(calls)
                return x, (0. if len(calls) == 1 else retry_obj), dict(
                    mult_g=np.zeros(len(model.cu)), status=0), np.arange(1+len(calls))

            with patch("bmr._relaxation.Relaxation.solve", solve), \
                 patch("bmr._staircase.min_eigenpair_syz", return_value=(-.1, np.ones(3))):
                U, lb, f, h = bm_l2([np.ones((1, 1))], [[0.]], [1.], [.2], .1, params)
            self.assertTrue(f["fallback_ran"])
            self.assertEqual(f["fallback_preset"], "adaptive_loqo")
            self.assertEqual(len(calls), 2)
            np.testing.assert_array_equal(calls[0][0], calls[1][0])
            self.assertEqual([warm for _, _, warm in calls], [None, None])
            self.assertEqual(calls[0][1]["mu_strategy"], "monotone")
            self.assertEqual(calls[1][1]["mu_oracle"], "loqo")
            for key in ("perturb_inc_fact", "perturb_inc_fact_first", "mu_init"):
                self.assertNotIn(key, calls[1][1])
            self.assertNotIn("warm_start_bound_push", calls[1][1])
            first, second = f["attempts"]
            self.assertEqual((first["ranks"], second["ranks"]), ([2], [2]))
            self.assertEqual((first["iters"], second["iters"]), ([1], [2]))
            self.assertEqual(lb, max(first["lb"], second["lb"]))
            won = retry_obj > 0
            self.assertEqual(f["selected_attempt"], "fallback" if won else "primary")
            self.assertEqual(U[1, 0], 2 if won else 1)
            self.assertEqual(h[0]["iter"], 2 if won else 1)
            self.assertEqual(f["bm"], retry_obj if won else 0.)

    def test_ties_and_retry_condition(self):
        def result(ranks, feas):
            return None, 1., dict(status=0, epsilon_feas=feas), [dict(r=r, iter=1) for r in ranks]

        for preset, feas, second_ranks, expected in (
                ("adaptive_loqo", .01, [2], "fallback"),
                ("adaptive_loqo", .01, [2, 3], "primary"),
                ("adaptive_loqo", 1e-6, None, "primary"),
                (None, .01, None, "primary")):
            outcomes = [result([2, 3], feas)]
            if second_ranks:
                outcomes.append(result(second_ranks, 0.))
            with patch("bmr._staircase._attempt", side_effect=outcomes) as attempt:
                _, _, f, _ = bm_l2([np.ones((1, 1))], [[0.]], [1.], [.2], .1,
                                    dict(InitU0=[.2, .2], MaxSearchRank=3, FallbackPreset=preset))
            self.assertEqual(attempt.call_count, len(outcomes))
            self.assertEqual(len(f["attempts"]), len(outcomes))
            self.assertEqual(f["fallback_ran"], second_ranks is not None)
            self.assertEqual(f["selected_attempt"], expected)


class TimingProtocol(TestCase):
    def test_preset_initialization_and_target(self):
        W = [np.eye(2), np.arange(20.).reshape(10, 2)]
        b = [np.zeros(2), np.zeros(10)]
        network = W, b, np.ones((2, 1)), np.array([7])
        result = (None, .9, dict(bm=1., status=0, epsilon_feas=0., epsilon_gap=.1),
                  [dict(r=2, iter=13)])
        for target, expected in ((3, 3), (None, 8)):
            with patch.object(timing, "bm_l2", return_value=result) as solver, \
                 patch.object(timing, "initial_activations", return_value=(np.ones(4), 1.)) as pgd, \
                 redirect_stdout(StringIO()), TemporaryDirectory() as outdir:
                timing.run_case(("ADV", "l2", 1., 0, target), network, PRESETS, seed=19,
                                outdir=outdir, state={"cpu": 0., "cap": 100.})
            pgd.assert_called_once()
            self.assertEqual(solver.call_count, len(PRESETS))
            initial = solver.call_args_list[0].args[-1]
            for call in solver.call_args_list:
                np.testing.assert_array_equal(call.args[2], W[-1][7]-W[-1][expected])
                for key in ("InitU0", "InitV0"):
                    np.testing.assert_array_equal(call.args[-1][key], initial[key])

    def test_lift_options_and_duals(self):
        calls = []
        def solve(model, x, options, debug, warm):
            calls.append((options.copy(), warm))
            return x, 0., dict(mult_g=np.zeros(len(model.cu)), mult_x_L=np.ones(len(x)),
                               mult_x_U=np.ones(len(x)), status=0), np.zeros(2)

        for preset, mu in (("warm_tight", 1e-6), ("monotone_warm_lift", 1e-3),
                           ("monotone_small_mu", 1e-3), ("monotone_gentle_lift", 1e-5)):
            calls.clear()
            params = dict(Preset="default", FallbackPreset=None, **PRESETS[preset], Display=False, Seed=0, InitU0=[.1, .1],
                          LB=[0., 0.], UB=[1., 1.], MaxSearchRank=3)
            with patch("bmr._relaxation.Relaxation.solve", solve), \
                 patch("bmr._staircase.min_eigenpair_syz", return_value=(-.1, np.ones(3))):
                bm_l2([np.ones((1,1))], [[0.]], [1.], [.1], .1, params)
            self.assertEqual([o["mu_init"] for o, _ in calls], [1e-3, mu])
            if preset == "monotone_gentle_lift":
                for options, _ in calls:
                    self.assertEqual(options["perturb_inc_fact"], 1.5)
                    self.assertEqual(options["perturb_inc_fact_first"], 2.0)
                    self.assertIsInstance(options["perturb_inc_fact_first"], float)
            self.assertNotIn("warm_start_init_point", calls[0][0])
            self.assertIsNone(calls[0][1])
            options, warm = calls[1]
            if preset != "warm_tight":
                self.assertFalse(any(key.startswith("warm_start_") and "push" in key for key in options))
            if preset == "monotone_small_mu":
                self.assertIsNone(warm)
                self.assertNotIn("warm_start_init_point", options)
            else:
                if preset == "warm_tight":
                    self.assertEqual(options["warm_start_init_point"], "yes")
                self.assertIsNotNone(warm)
                np.testing.assert_array_equal(warm["zl"], [1, 1, 1, 1, 0, 0])


if __name__ == "__main__":
    main()
