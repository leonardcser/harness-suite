"""SPEC.md and the suite's checks list the same cases."""

import unittest

from harness_suite import spec
from harness_suite.scenarios import all_checks


class Spec(unittest.TestCase):
    def test_every_check_is_in_the_spec_once(self):
        found = [c["check"] for a in spec.tree() for s in a["sections"] for c in s["cases"]]
        self.assertEqual(len(found), len(set(found)))
        self.assertCountEqual(found, [info.id for info, _ in all_checks()])


if __name__ == "__main__":
    unittest.main()
