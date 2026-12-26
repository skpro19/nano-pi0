"""Offline regression checks for Vast provisioning and pre-launch cleanup."""

from pathlib import Path
import sys
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/commands/vast-train/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import provision


class ProvisionTests(unittest.TestCase):
    def test_actual_price_is_independent_of_offer_cap(self):
        self.assertEqual(provision._actual_price({"dph_total": "0.91"}), 0.91)
        self.assertEqual(provision._actual_price({"dph_total": 0}), 0)

    def test_invalid_actual_price_blocks_setup(self):
        records = [{}, *({"dph_total": value} for value in (
            None, True, False, -1, "unknown", "NaN", "inf", 10**400, []))]
        for record in records:
            with self.subTest(record=record), self.assertRaisesRegex(provision.Blocked, "dph_total"):
                provision._actual_price(record)

    def test_quarantine_requires_gpu_start_failure(self):
        for message in ("GPU error", "Failed to initialize GPUs", "Unable to start the GPU"):
            with self.subTest(message=message):
                self.assertTrue(provision._gpu_start_failure(message))
        for message in ("Unable to start container", "unable to start GPUless service",
                        "Unable to start container with GPU support", "Waiting for GPU"):
            with self.subTest(message=message):
                self.assertFalse(provision._gpu_start_failure(message))

    def test_preflight_deletes_only_once_unless_cleanup_needed(self):
        # Mock both credential acquisition and all HTTP transport.
        ok = mock.MagicMock()
        ok.__enter__.return_value.status = 204
        for responses, methods in (([ok, ok], ["PUT", "DELETE"]),
                                   ([ok, OSError(), ok], ["PUT", "DELETE", "DELETE"]),
                                   ([OSError()], ["PUT"])):
            with self.subTest(methods=methods), \
                    mock.patch.object(provision, "export_credentials"), \
                    mock.patch.object(provision, "presign", return_value="https://example.invalid"), \
                    mock.patch.object(provision.urllib.request, "urlopen", side_effect=responses) as send:
                if len(methods) == 2:
                    provision.verify_s3_access()
                else:
                    with self.assertRaises(provision.Blocked):
                        provision.verify_s3_access()
                self.assertEqual([call.args[0].method for call in send.call_args_list], methods)


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.attempt = {"instance_id": 42, "label": "exact", "status": "accepted"}
        self.state = {"instance_id": 42, "attempts": [self.attempt]}
        self.journal = mock.Mock(directory=Path("logs"))
        self.save = mock.Mock()

    def cleanup(self):
        return provision.cleanup_unlaunched(journal=self.journal, state=self.state, save=self.save)

    def test_cleanup_verifies_absence_before_saving(self):
        records = [{"id": 42, "label": "exact"}]
        with mock.patch.object(provision, "instances", side_effect=[records, []]):
            self.assertEqual(self.cleanup(), "removed_and_verified")
        self.assertEqual(self.journal.run.call_args.kwargs["args"],
                         ["vastai", "destroy", "instance", "42", "-y"])
        self.assertEqual(self.attempt["status"], "removed")
        self.save.assert_called_once()

    def test_cleanup_rejects_mismatched_label(self):
        with mock.patch.object(provision, "instances", return_value=[{"id": 42, "label": "other"}]), \
                self.assertRaises(provision.Blocked):
            self.cleanup()
        self.journal.run.assert_not_called()

    def test_cleanup_refuses_ambiguous_or_inconsistent_state(self):
        for changes in ({"instance_id": 43}, {"attempts": [self.attempt, dict(self.attempt)]},
                        {"training_launch_requested": True}):
            with self.subTest(changes=changes), mock.patch.dict(self.state, changes), \
                    mock.patch.object(provision, "instances") as query, self.assertRaises(provision.Blocked):
                self.cleanup()
            query.assert_not_called()
        self.journal.run.assert_not_called()

    def test_failed_verification_does_not_mark_removed(self):
        responses = [[{"id": 42, "label": "exact"}], provision.Blocked("API unavailable")]
        with mock.patch.object(provision, "instances", side_effect=responses), \
                self.assertRaises(provision.Blocked):
            self.cleanup()
        self.assertEqual(self.attempt["status"], "accepted")
        self.save.assert_not_called()
