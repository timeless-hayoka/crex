import json
import unittest

from core.dii_tracker import DIITracker
from core.roi_dashboard import build_roi_dashboard
from scripts.cognitive_governor_measurements import run_measurement


class MeasurementRegressionTests(unittest.TestCase):
    def test_governor_dii_and_roi(self):
        governor = run_measurement(seed=7, turns=45)
        self.assertEqual(sum(governor["mode_distribution"].values()), 45)
        self.assertLess(governor["fitted_alpha_error"], 0.000002)
        self.assertGreater(governor["counterfactual_gate_savings"], 0)
        self.assertLess(
            governor["mean_gated_response_len"], governor["mean_ungated_response_len"]
        )

        tracker = DIITracker()
        self.assertFalse(tracker.is_awake())
        readings = [
            tracker.update_from_interaction(text)
            for text in (
                "Short baseline.",
                "A longer reflection explores several different causes and tradeoffs.",
            )
        ]
        self.assertTrue(tracker.is_awake())
        self.assertTrue(all(0 <= reading <= 1 for reading in readings), readings)
        self.assertGreater(tracker.variance(), 0)

        savings_fraction = (
            governor["counterfactual_gate_savings"]
            / governor["counterfactual_ungated_stress_drain"]
        )
        # Fixed synthetic costs make aggregation comparable across machines.
        rows = build_roi_dashboard(
            [
                {"subsystem": "governor", "cost_ms": 2, "benefit": savings_fraction},
                *({"subsystem": "DII", "cost_ms": cost} for cost in (1, 3)),
            ]
        )
        by_name = {row["subsystem"]: row for row in rows}
        self.assertGreater(by_name["governor"]["roi_per_ms"], 0)
        self.assertAlmostEqual(
            by_name["governor"]["roi_per_ms"], savings_fraction / 2, places=6
        )
        self.assertEqual(by_name["DII"]["samples"], 2)
        self.assertEqual(by_name["DII"]["mean_cost_ms"], 2)
        self.assertEqual(by_name["DII"]["benefit_label"], "unknown")
        self.assertIsNone(by_name["DII"]["roi_per_ms"])
        print(
            json.dumps(
                {
                    "alpha_error": governor["fitted_alpha_error"],
                    "gate_savings_fraction": savings_fraction,
                    "dii_variance": tracker.variance(),
                    "roi": rows,
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    unittest.main()
