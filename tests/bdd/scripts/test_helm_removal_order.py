# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import queue
import unittest

from check_helm_removal_order import RemovalOrder, read_events


def pod(name, grace=None):
    metadata = {"name": name}
    if grace is not None:
        metadata.update(deletionTimestamp="2026-12-12T00:00:00Z", deletionGracePeriodSeconds=grace)
    return {"metadata": metadata}


def observe(*events):
    order = RemovalOrder()
    for elapsed, (event, item) in enumerate(events):
        error = order.observe(elapsed, event, item)
        if error:
            return order, error
    return order, None


RUNNING = [("ADDED", pod("utils")), ("ADDED", pod("chart")), ("ADDED", pod("nvcf-smb-server"))]


class RemovalOrderTests(unittest.TestCase):
    def test_chart_stops_after_the_utils_pod(self):
        # The kubelet's zero-grace delete and the delete event both mean the utils pod stopped.
        for utils_stopped in (("MODIFIED", pod("utils", grace=0)), ("DELETED", pod("utils", grace=120))):
            order, error = observe(*RUNNING, ("MODIFIED", pod("utils", grace=120)), utils_stopped,
                                   ("MODIFIED", pod("chart", grace=30)), ("DELETED", pod("chart", grace=0)))
            self.assertIsNone(error)
            self.assertTrue(order.removed)
            self.assertEqual((order.utils_stopped_at, order.chart_stopped_at), (4, 5))

    def test_chart_stopping_while_the_utils_pod_runs_fails(self):
        # Every event counts, however quickly the chart pod goes.
        for utils in ([], [("MODIFIED", pod("utils", grace=120))]):
            for chart in (("MODIFIED", pod("chart", grace=30)), ("DELETED", pod("chart"))):
                _, error = observe(*RUNNING, *utils, chart, ("DELETED", pod("utils")))
                self.assertEqual(error, "chart pod chart was asked to stop while the utils pod was running")

    def test_watch_output_becomes_events(self):
        # kubectl prints each event on one line; older versions indent it.
        compact = '{"type":"ADDED","object":{"metadata":{"name":"utils"}}}\n'
        indented = '{\n    "type": "DELETED",\n    "object": {\n        "metadata": {\n            "name": "chart"\n        }\n    }\n}\n'
        events = queue.Queue()
        read_events(io.StringIO(compact + indented), events)
        self.assertEqual([events.get_nowait() for _ in range(3)],
                         [("ADDED", pod("utils")), ("DELETED", pod("chart")), None])


if __name__ == "__main__":
    unittest.main()
