import json
import tempfile
import unittest
from pathlib import Path

from src.agents.audit_agent import (
    AuditLog,
    tamper_injection_detected,
    verify_log_consistency,
)


class AuditAgentTests(unittest.TestCase):
    def _log(self, root, entries=5):
        log = AuditLog(root / "audit.jsonl")
        for index in range(entries):
            log.append([b"ct-a", bytes([index])], [b"out", bytes([index])], timestamp=float(index))
        return log

    def test_intact_chain_verifies_and_links_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = self._log(Path(tmp))
            records = [json.loads(line) for line in log.path.read_text().splitlines()]

            self.assertTrue(verify_log_consistency(log.path))
            self.assertEqual(records[0]["prev_hash"], "0" * 64)
            for previous, current in zip(records, records[1:]):
                self.assertEqual(current["prev_hash"], previous["entry_hash"])

    def test_mutated_past_entry_breaks_the_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = self._log(Path(tmp))
            lines = log.path.read_text().splitlines()
            record = json.loads(lines[1])
            record["output_commitment"] = "f" * 64
            lines[1] = json.dumps(record)
            log.path.write_text("\n".join(lines) + "\n")

            self.assertFalse(verify_log_consistency(log.path))

    def test_deleted_entry_breaks_the_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = self._log(Path(tmp))
            lines = log.path.read_text().splitlines()
            log.path.write_text("\n".join(lines[:2] + lines[3:]) + "\n")

            self.assertFalse(verify_log_consistency(log.path))

    def test_tamper_injection_is_detected_without_touching_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = self._log(Path(tmp))
            before = log.path.read_text()

            self.assertTrue(tamper_injection_detected(log.path))
            self.assertEqual(log.path.read_text(), before)

    def test_reopening_continues_the_same_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = self._log(Path(tmp), entries=2)
            reopened = AuditLog(log.path)
            reopened.append(b"x", b"y", timestamp=9.0)

            self.assertEqual(reopened.count, 3)
            self.assertTrue(verify_log_consistency(log.path))

    def test_missing_or_empty_log_is_not_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            self.assertFalse(verify_log_consistency(path))
            path.write_text("")
            self.assertFalse(verify_log_consistency(path))


if __name__ == "__main__":
    unittest.main()
