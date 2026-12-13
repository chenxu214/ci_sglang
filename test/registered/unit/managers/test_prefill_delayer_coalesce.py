import unittest

from sglang.srt.managers.prefill_delayer import (
    CoalesceParams,
    CoalesceState,
    decide_coalesce,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

P = CoalesceParams(dp_size=2, chunk=16384, interval=10, stall_ticks=3, ttft_ticks=8)


def tick(
    state,
    armed=False,
    prefillable=(1, 1),
    running=(30, 30),
    pending=(16384, 16384),
    queue=(5, 5),
    partial=(0, 0),
    kv_high=(0, 0),
    params=P,
    high_hit=(),
    expired=(),
):
    return decide_coalesce(
        state,
        params,
        armed=armed,
        prefillable=prefillable,
        running=running,
        pending=pending,
        queue=queue,
        partial=partial,
        kv_high=kv_high,
        high_hit=high_hit,
        expired=expired,
    )


class TestPrefillDelayerCoalesce(CustomTestCase):
    def test_high_hit_device_thresholds_and_warmup(self):
        self.assertTrue(P.is_high_hit(136479, 136448, 700))
        self.assertTrue(P.is_high_hit(131073, 131072, 700))
        self.assertFalse(P.is_high_hit(131073, 131072, 1))
        self.assertFalse(P.is_high_hit(131073, 0, 700))
        self.assertFalse(P.is_high_hit(131073, 130816, 700))
        self.assertFalse(P.is_high_hit(100, 98, 700))

    def test_idle_high_hit_batch(self):
        params = CoalesceParams(dp_size=2, chunk=1024, interval=2, high_hit_min_bs=8)
        for expected, overrides in (
            ("high_hit_wait", dict()),
            ("high_hit_wait", dict(prefillable=(1, 0), queue=(1, 0), high_hit=(1, 0))),
            ("high_hit_ready", dict(queue=(8, 8), high_hit=(8, 8))),
            ("high_hit_timeout", dict(expired=(0, 1))),
            ("no_decode", dict(params=P)),
            ("no_decode", dict(high_hit=(8, 6))),
            ("no_decode", dict(kv_high=(1, 0))),
            ("no_decode", dict(partial=(0, 1))),
            ("interval", dict(running=(0, 1), armed=True)),
        ):
            with self.subTest(expected=expected, overrides=overrides):
                inputs = dict(
                    params=params, running=(0, 0), queue=(8, 7), high_hit=(8, 7)
                )
                _, allow, reason = tick(CoalesceState(), **(inputs | overrides))
                self.assertEqual(reason, expected)
                self.assertEqual(allow, expected not in ("high_hit_wait", "interval"))

    def test_fires_at_once_when_nothing_is_worth_waiting_for(self):
        for case in (
            dict(prefillable=(0, 0), pending=(0, 0)),  # nothing to prefill
            dict(running=(0, 0)),  # no decode to protect
            dict(),  # every rank has a full chunk
            dict(prefillable=(1, 0), pending=(100, 0), kv_high=(1, 0)),  # KV high
        ):
            with self.subTest(case=case):
                _, allow, _ = tick(CoalesceState(), **case)
                self.assertTrue(allow)

    def test_every_hold_ends_within_the_ttft_bound(self):
        bound = P.interval + P.ttft_ticks + 1
        for case in (
            dict(armed=True),  # decode interval
            dict(prefillable=(1, 0), pending=(16384, 0)),  # unaligned, peer decodes
            dict(pending=(2000, 2000)),  # underfilled
            dict(prefillable=(1, 0), pending=(16384, 0), partial=(1, 0)),
        ):
            with self.subTest(case=case):
                state = CoalesceState()
                for passes in range(1, bound + 1):
                    state, allow, _ = tick(state, **case)
                    case.pop("armed", None)
                    if allow:
                        break
                self.assertTrue(allow, f"still holding after {passes} passes")


if __name__ == "__main__":
    unittest.main()
