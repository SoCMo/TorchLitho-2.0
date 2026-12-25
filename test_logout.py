"""Simulated logind states only. No login changes or network calls."""
import unittest
from unittest.mock import patch
from check_logout import logged_in


class LogoutTests(unittest.TestCase):
    def test_sessions(self):
        for responses, expected in [
            ([""],False), (["1","closing"],False),
            (["1 2","closing","active"],True), (["3","online"],True),
            (["4",""],True),
        ]:
            with self.subTest(responses=responses), patch(
                    "check_logout.os.getuid",return_value=1000,create=True), patch(
                    "check_logout.subprocess.check_output",side_effect=responses):
                self.assertEqual(logged_in(),expected)

    def test_fail_closed(self):
        with patch("check_logout.os.getuid",return_value=1000,create=True), patch(
                "check_logout.subprocess.check_output",side_effect=OSError):
            with self.assertRaises(OSError):
                logged_in()


class ProbeTests(unittest.TestCase):
    def simulate(self, states, answer):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from contextlib import ExitStack
        import check_logout

        with ExitStack() as stack:
            root = Path(stack.enter_context(TemporaryDirectory()))
            folder = root/".local/state/litho-jobs/SOC-13-sim"
            folder.mkdir(parents=True)
            (folder/"state.json").write_text('{"state":"done"}')
            (folder/"result-1.txt").write_text(answer)
            def mock(name, **kwargs):
                return stack.enter_context(patch("check_logout."+name,**kwargs))
            mock("sys.argv",new=["check_logout.py","SOC-13-sim"])
            mock("os.umask")
            mock("subprocess.check_output",return_value="task/SOC-13")
            mock("Path.home",return_value=root)
            mock("time.sleep")
            mock("time.monotonic",side_effect=range(1000))
            mock("logged_in",side_effect=states)
            submit = mock("subprocess.run")
            try:
                check_logout.main()
            finally:
                self.calls = submit.call_count
            return json.loads((folder/"offline.json").read_text())

    def test_never_offline(self):
        with self.assertRaisesRegex(SystemExit,"No verified logout"):
            self.simulate([True]*200,"")
        self.assertEqual(self.calls,0)

    def test_login_invalidates_result(self):
        with self.assertRaisesRegex(SystemExit,"Login during test"):
            self.simulate([False]*11+[True],"SOC13_OFFLINE KILL")

    def test_no_false_success(self):
        with self.assertRaisesRegex(SystemExit,"Unexpected review"):
            self.simulate([False]*100,"no answer")

    def test_completed(self):
        evidence = self.simulate([False]*100,"SOC13_OFFLINE KILL")
        self.assertGreaterEqual(evidence["quiet_seconds"],20)
        self.assertEqual(self.calls,1)
