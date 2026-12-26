"""Static regression guards for bounded browser-runtime recovery scheduling."""
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = (REPO_ROOT / "index.html").read_text(encoding="utf-8")


class CoreRuntimeRecoveryTests(unittest.TestCase):
    def test_runtime_recovery_retry_is_bounded_and_only_for_recovery_wait(self):
        self.assertIn("const AGENT_RUNTIME_RECOVERY_MAX_ATTEMPTS=5;", SOURCE)
        self.assertIn(
            "if(agentAutoSession&&agentAutoSession.status==='recovery-wait'&&!agentPaused)",
            SOURCE,
        )
        self.assertIn(
            "if(recoveryAttempts<AGENT_RUNTIME_RECOVERY_MAX_ATTEMPTS)",
            SOURCE,
        )
        self.assertIn(
            "agentAutoSession.recoveryResumeAttempts=recoveryAttempts+1",
            SOURCE,
        )
        self.assertIn(
            "agentAutoSession.status='repair-blocked';agentAutoSession.stage='лимит автоматического восстановления исчерпан'",
            SOURCE,
        )

    def test_retry_resumes_saved_core_session_after_cooldown(self):
        self.assertIn(
            "agentAutoTimer=setTimeout(()=>{agentAutoTimer=null;if(!agentPaused&&!document.hidden){const start=$('#agentStart');if(start)start.click();}},retryDelay);",
            SOURCE,
        )
        self.assertIn(
            "agentAutoSession.recoveryResumeAttempts=0;agentAutoCycles=agentAutoSession.completedCycles",
            SOURCE,
        )

    def test_unrelated_failures_do_not_get_an_automatic_retry(self):
        self.assertIn(
            "if(agentAutoSession&&agentAutoSession.status==='recovery-wait'&&!agentPaused)",
            SOURCE,
        )
        self.assertIn(
            "agentAutonomous=false;",
            SOURCE,
        )


if __name__ == "__main__":
    unittest.main()
