import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path


class AgentLoop:
    def __init__(self, base_dir, benchmark_path, artifact_dir, min_improvement=0.03, timeout=120):
        self.base_dir = Path(base_dir).resolve()
        self.benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
        self.artifact_dir = Path(artifact_dir).resolve()
        self.min_improvement = min_improvement
        self.timeout = timeout
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def _command(self, key):
        command = self.benchmark[key]
        return [sys.executable if token == "{python}" else token for token in command]

    def _run(self, key, cwd):
        completed = subprocess.run(
            self._command(key),
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=self.timeout,
            check=False,
        )
        return {
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    @staticmethod
    def _last_json(stdout):
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line:
                return json.loads(line)
        raise ValueError("performance command did not emit JSON")

    def _measure(self, repo):
        correctness = self._run("correctness_command", repo)
        if correctness["returncode"] != 0:
            return {
                "ok": False,
                "stage": "correctness",
                "error": correctness["stderr"] or correctness["stdout"],
            }
        performance = self._run("performance_command", repo)
        if performance["returncode"] != 0:
            return {
                "ok": False,
                "stage": "performance",
                "error": performance["stderr"] or performance["stdout"],
            }
        metrics = self._last_json(performance["stdout"])
        score = float(metrics["score"])
        if not math.isfinite(score) or score <= 0:
            raise ValueError("score must be a positive finite number")
        return {"ok": True, "metrics": metrics}

    @staticmethod
    def _safe_relative(path_text):
        path = Path(path_text)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe patch path: {path_text}")
        return path

    @classmethod
    def _apply_patch(cls, repo, proposal):
        changes = proposal.get("changes", [])
        if len(changes) != 1:
            raise ValueError("one change is required in the MVP")
        change = changes[0]
        path = repo / cls._safe_relative(change["path"])
        original = path.read_text(encoding="utf-8")
        old = change["old"]
        if original.count(old) != 1:
            raise ValueError("patch context must match exactly once")
        path.write_text(original.replace(old, change["new"], 1), encoding="utf-8")

    def run(self, proposal):
        run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
        run_dir = self.artifact_dir / run_id
        candidate = run_dir / "candidate"
        run_dir.mkdir(parents=True)
        shutil.copytree(self.base_dir, candidate)
        baseline = self._measure(self.base_dir)
        record = {
            "run_id": run_id,
            "hypothesis": proposal.get("hypothesis", ""),
            "baseline": baseline,
            "candidate": None,
            "accepted": False,
            "candidate_dir": str(candidate),
        }
        try:
            self._apply_patch(candidate, proposal)
            candidate_result = self._measure(candidate)
            record["candidate"] = candidate_result
            if baseline["ok"] and candidate_result["ok"]:
                before = float(baseline["metrics"]["score"])
                after = float(candidate_result["metrics"]["score"])
                record["improvement"] = after / before - 1
                record["accepted"] = record["improvement"] >= self.min_improvement
        except Exception as exc:
            record["candidate"] = {"ok": False, "stage": "patch", "error": str(exc)}
        with (self.artifact_dir / "results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def main():
    root = Path(__file__).resolve().parent
    proposal_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "proposal.json"
    loop = AgentLoop(root / "fixture_repo", root / "benchmark.json", root / "artifacts")
    record = loop.run(json.loads(proposal_path.read_text(encoding="utf-8")))
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0 if record["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
