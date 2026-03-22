"""
AutoAI: Autonomous ML Experiment Runner for Spark DGX
Replaces Karpathy's "use Claude Code CLI manually" with an autonomous loop.

The loop (runs FOREVER until you stop it):
  1. Read program.md (the spec)
  2. Agent modifies train.py with an experiment idea
  3. git commit
  4. Run training (5 min time budget)
  5. Parse val_bpb from output
  6. Better? → keep (advance branch) : discard (git reset)
  7. Log to results.tsv
  8. Repeat

Usage:
  python autoai.py --tag mar21
  python autoai.py --tag mar21 --max-experiments 50
"""

import argparse
import subprocess
import sys
import json
import re
import time
from datetime import datetime
from pathlib import Path

import anyio
from claude_agent_sdk import query, ClaudeAgentOptions, ResultMessage, SystemMessage


AGENT_PROMPT = """You are AutoAI, an autonomous ML researcher running experiments on a
single-GPU setup (NVIDIA Spark DGX, GB10).

## Your task

Modify train.py to improve val_bpb (lower is better). You have a fixed 5-minute
training budget per experiment.

## Rules

- ONLY modify train.py — prepare.py is READ-ONLY
- Do NOT install new packages
- Do NOT modify the evaluation harness (evaluate_bpb in prepare.py)
- Everything is fair game in train.py: architecture, optimizer, hyperparameters,
  batch size, model depth, window patterns, learning rates, etc.
- Keep changes focused — one idea per experiment
- Simpler is better. If removing code gives equal results, that's a win.
- This GPU does NOT support flash-attn3 or torch.compile — respect the
  USE_FLASH_ATTN and USE_TORCH_COMPILE flags already in the code

## Current state

Best val_bpb so far: {best_bpb}
Experiments run: {num_experiments}

## Previous results

{results_history}

## What to do now

{instruction}

Read train.py, form a hypothesis, make ONE focused change, and explain what you changed and why.
"""

FIRST_RUN_INSTRUCTION = """This is the FIRST experiment. Run the baseline without changes.
Just read train.py to understand the code, then confirm you're ready.
Do NOT modify train.py for the baseline run."""

EXPERIMENT_INSTRUCTION = """Look at the results history. What hasn't been tried yet?
Form a hypothesis for improving val_bpb. Make ONE change to train.py.
Explain your reasoning briefly."""

FIX_INSTRUCTION = """The last experiment CRASHED. Here's the error:

```
{error}
```

Read train.py and fix the crash. If the idea is fundamentally broken, revert to the
last working state and try something else."""


class AutoAI:
    """Autonomous ML experiment loop."""

    def __init__(self, tag: str, max_experiments: int = 0, run_timeout: int = 600):
        self.cwd = Path.cwd()
        self.tag = tag
        self.branch = f"autoresearch/{tag}"
        self.max_experiments = max_experiments  # 0 = infinite
        self.run_timeout = run_timeout
        self.results_file = self.cwd / "results.tsv"
        self.session_id = None
        self.best_bpb = float("inf")
        self.experiments = []

    # ── Git helpers ──

    def git(self, *args) -> str:
        result = subprocess.run(
            ["git"] + list(args), cwd=str(self.cwd),
            capture_output=True, text=True, timeout=30,
        )
        return result.stdout.strip()

    def git_commit(self, message: str) -> str:
        self.git("add", "train.py")
        self.git("commit", "-m", f"[AutoAI] {message}")
        return self.git("rev-parse", "--short", "HEAD")

    def git_reset_to(self, commit: str):
        self.git("reset", "--hard", commit)

    def get_head_commit(self) -> str:
        return self.git("rev-parse", "--short", "HEAD")

    # ── Training ──

    def run_training(self) -> dict:
        """Run train.py, capture output, parse metrics."""
        try:
            result = subprocess.run(
                ["uv", "run", "train.py"],
                capture_output=True, text=True, timeout=self.run_timeout,
                cwd=str(self.cwd),
            )
            output = result.stdout + result.stderr

            # Save full log
            log_file = self.cwd / "run.log"
            log_file.write_text(output)

            if result.returncode != 0:
                return {"success": False, "output": output[-2000:]}

            # Parse metrics from output
            metrics = {}
            for line in output.splitlines():
                for key in ["val_bpb", "training_seconds", "total_seconds",
                            "peak_vram_mb", "mfu_percent", "total_tokens_M",
                            "num_steps", "num_params_M", "depth"]:
                    match = re.match(rf"^{key}:\s+(.+)", line.strip())
                    if match:
                        try:
                            metrics[key] = float(match.group(1))
                        except ValueError:
                            metrics[key] = match.group(1)

            if "val_bpb" not in metrics:
                return {"success": False, "output": output[-2000:]}

            metrics["success"] = True
            metrics["output"] = output[-2000:]
            return metrics

        except subprocess.TimeoutExpired:
            return {"success": False, "output": "TIMEOUT: training exceeded 10 minutes"}

    # ── Results logging ──

    def init_results_file(self):
        if not self.results_file.exists():
            self.results_file.write_text("commit\tval_bpb\tmemory_gb\tstatus\tdescription\n")

    def log_result(self, commit: str, val_bpb: float, memory_gb: float,
                   status: str, description: str):
        entry = {
            "commit": commit, "val_bpb": val_bpb, "memory_gb": memory_gb,
            "status": status, "description": description,
        }
        self.experiments.append(entry)
        with open(self.results_file, "a") as f:
            f.write(f"{commit}\t{val_bpb:.6f}\t{memory_gb:.1f}\t{status}\t{description}\n")

    def get_results_history(self) -> str:
        if not self.experiments:
            return "No experiments run yet."
        lines = ["commit\tval_bpb\tmemory_gb\tstatus\tdescription"]
        for e in self.experiments[-20:]:  # Last 20
            lines.append(f"{e['commit']}\t{e['val_bpb']:.6f}\t{e['memory_gb']:.1f}\t{e['status']}\t{e['description']}")
        return "\n".join(lines)

    # ── Agent ──

    async def agent(self, instruction: str) -> str:
        """Send prompt to Claude agent."""
        prompt = AGENT_PROMPT.format(
            best_bpb=f"{self.best_bpb:.6f}" if self.best_bpb < float("inf") else "N/A (baseline not run)",
            num_experiments=len(self.experiments),
            results_history=self.get_results_history(),
            instruction=instruction,
        )

        result_text = ""
        options = ClaudeAgentOptions(
            allowed_tools=["Read", "Edit", "Write", "Glob", "Grep"],
            cwd=str(self.cwd),
        )
        if self.session_id:
            options = ClaudeAgentOptions(resume=self.session_id)

        async for message in query(prompt=prompt, options=options):
            if isinstance(message, SystemMessage) and message.subtype == "init":
                self.session_id = message.data.get("session_id")
            if isinstance(message, ResultMessage):
                result_text = message.result

        return result_text

    # ── The Loop ──

    async def run(self):
        print("=" * 60)
        print("AutoAI — Autonomous ML Experiment Runner")
        print("=" * 60)
        print(f"  Branch:    {self.branch}")
        print(f"  Max runs:  {self.max_experiments or 'infinite'}")
        print(f"  Timeout:   {self.run_timeout}s per experiment")
        print("=" * 60)

        # Setup branch
        self.git("checkout", "-b", self.branch)
        self.init_results_file()

        experiment_num = 0

        # ── Baseline run ──
        print(f"\n{'─'*50}")
        print(f"Experiment 0: BASELINE")
        print(f"{'─'*50}\n")

        await self.agent(FIRST_RUN_INSTRUCTION)

        print("  Running baseline training (5 min)...")
        metrics = self.run_training()

        if metrics["success"]:
            val_bpb = metrics["val_bpb"]
            memory_gb = metrics.get("peak_vram_mb", 0) / 1024
            self.best_bpb = val_bpb
            commit = self.get_head_commit()
            self.log_result(commit, val_bpb, memory_gb, "keep", "baseline")
            print(f"  Baseline: val_bpb={val_bpb:.6f}  memory={memory_gb:.1f}GB")
        else:
            print(f"  Baseline FAILED: {metrics['output'][-500:]}")
            return

        last_good_commit = self.get_head_commit()

        # ── Experiment loop (runs until stopped) ──
        while True:
            experiment_num += 1

            if self.max_experiments and experiment_num > self.max_experiments:
                print(f"\n  Reached max experiments ({self.max_experiments})")
                break

            print(f"\n{'─'*50}")
            print(f"Experiment {experiment_num} (best: {self.best_bpb:.6f})")
            print(f"{'─'*50}\n")

            # Ask agent to modify train.py
            description = await self.agent(EXPERIMENT_INSTRUCTION)
            description_short = description[:100].replace("\t", " ").replace("\n", " ")

            # Commit the change
            commit = self.git_commit(f"exp {experiment_num}: {description_short}")

            # Run training
            print(f"  Training... (5 min budget)")
            metrics = self.run_training()

            if not metrics["success"]:
                # CRASH
                print(f"  CRASH")
                self.log_result(commit, 0.0, 0.0, "crash", description_short)
                self.git_reset_to(last_good_commit)

                # Try to fix
                await self.agent(FIX_INSTRUCTION.format(error=metrics["output"][-1500:]))
                continue

            val_bpb = metrics["val_bpb"]
            memory_gb = metrics.get("peak_vram_mb", 0) / 1024

            if val_bpb < self.best_bpb:
                # KEEP — improved!
                improvement = self.best_bpb - val_bpb
                self.best_bpb = val_bpb
                last_good_commit = commit
                self.log_result(commit, val_bpb, memory_gb, "keep", description_short)
                print(f"  KEEP: val_bpb={val_bpb:.6f} (-{improvement:.6f})")

            else:
                # DISCARD — no improvement
                self.log_result(commit, val_bpb, memory_gb, "discard", description_short)
                print(f"  DISCARD: val_bpb={val_bpb:.6f} (best={self.best_bpb:.6f})")
                self.git_reset_to(last_good_commit)

        # Summary
        print(f"\n{'='*60}")
        print(f"AutoAI Finished")
        print(f"{'='*60}")
        print(f"  Total experiments: {len(self.experiments)}")
        print(f"  Best val_bpb:      {self.best_bpb:.6f}")
        kept = sum(1 for e in self.experiments if e["status"] == "keep")
        print(f"  Kept:              {kept}")
        print(f"  Results:           {self.results_file}")


async def main():
    parser = argparse.ArgumentParser(description="AutoAI: Autonomous ML Experiments")
    parser.add_argument("--tag", required=True, help="Run tag (e.g. mar21). Creates branch autoresearch/<tag>")
    parser.add_argument("--max-experiments", type=int, default=0, help="Max experiments (0 = infinite, runs until stopped)")
    parser.add_argument("--timeout", type=int, default=600, help="Timeout per experiment in seconds (default: 600)")

    args = parser.parse_args()

    ai = AutoAI(
        tag=args.tag,
        max_experiments=args.max_experiments,
        run_timeout=args.timeout,
    )

    await ai.run()


if __name__ == "__main__":
    anyio.run(main)
