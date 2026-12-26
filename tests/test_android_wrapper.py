import hashlib
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class AndroidWrapperTest(unittest.TestCase):
    def test_official_gradle_8111_wrapper_and_distribution(self):
        wrapper = ROOT / "gradle" / "wrapper"
        properties = (wrapper / "gradle-wrapper.properties").read_text()
        self.assertIn(
            "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.11.1-bin.zip",
            properties.splitlines(),
        )
        self.assertIn(
            "distributionSha256Sum=f397b287023acdba1e9f6fc5ea72d22dd63669d59ed4a289a29b1a76eee151c6",
            properties.splitlines(),
        )
        self.assertEqual(
            hashlib.sha256((wrapper / "gradle-wrapper.jar").read_bytes()).hexdigest(),
            "2db75c40782f5e8ba1fc278a5574bab070adccb2d21ca5a6e5ed840888448046",
        )

    def test_android_workflow_has_pinned_actions_and_validates_wrapper(self):
        workflow = (ROOT / ".github" / "workflows" / "android-test.yml").read_text()
        actions = re.findall(r"^\s*-\s*uses:\s*(\S+)", workflow, re.MULTILINE)
        self.assertTrue(actions)
        self.assertTrue(all(re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", action) for action in actions))
        self.assertTrue(any(action.startswith("gradle/actions/wrapper-validation@") for action in actions))
        self.assertIn("persist-credentials: false", workflow)
        self.assertIn("if: github.event.repository.private == true", workflow)
        self.assertIn("contents: read", workflow)


if __name__ == "__main__":
    unittest.main()
