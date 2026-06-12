#!/usr/bin/env python3
"""agent-flow — a minimal, transparent multi-step (ReAct) document-analyst agent.

One file, pure stdlib, no framework. The agent answers a task about a folder
of documents by iterating: think → pick a tool → observe → repeat → report.
Every claim in the final report carries file:line provenance.

LLM backend is provider-agnostic: any CLI that reads a prompt on stdin and
prints a completion works. Default: `claude -p` (Claude Code CLI).

Usage:
  python3 agent.py --docs <folder> --task "question" [--out report.md]
                   [--max-steps 8] [--approve] [--trace trace.json] [--verbose]

  --approve   human-in-the-loop gate: every tool call waits for approval;
              you can also inject feedback the agent sees as an observation.

Env:
  AGENTFLOW_LLM_CMD   LLM command (default: "claude -p")
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys

from retrieval import Index

SYSTEM_PROMPT = """You are agent-flow, a document-analyst agent. Answer the TASK using ONLY the document corpus, via tools.

Respond with EXACTLY ONE JSON object — no prose around it, no markdown fence:
{"thought": "<short reasoning>", "action": "<tool name>", "args": {<tool args>}}

Tools:
- list_files  args: {}                                   list documents in the corpus
- search_docs args: {"query": "<text>", "k": 5}          keyword search; returns chunks with file:line provenance
- read_file   args: {"path": "<rel>", "start": 1, "end": 120}   read (part of) one document
- finish      args: {"report": "<markdown>"}             final report; the ONLY way to end

Rules:
- Ground every claim in the corpus; cite as (file:start-end).
- If the corpus does not contain the answer, say so in the report — never invent.
- End the report with a "## Sources" section listing every citation used.
- Be economical: search first, read only what you need, finish as soon as you can answer well."""

OBSERVATION_LIMIT = 6000
READ_LINE_LIMIT = 200


class Tools:
    def __init__(self, docs_folder):
        self.folder = os.path.abspath(docs_folder)
        self.index = Index(self.folder)
        self.citations = set()

    def list_files(self):
        files = sorted({c["file"] for c in self.index.chunks})
        return "\n".join(files) if files else "(corpus is empty)"

    def search_docs(self, query, k=5):
        results = self.index.search(str(query), k=int(k))
        if not results:
            return "NO MATCHES — try other terms, or report honestly that the corpus lacks this."
        out = []
        for score, c in results:
            ref = f"{c['file']}:{c['start']}-{c['end']}"
            self.citations.add(ref)
            out.append(f"[score={score}] {ref}\n{c['text']}")
        return "\n\n".join(out)

    def read_file(self, path, start=1, end=None):
        full = os.path.abspath(os.path.join(self.folder, str(path)))
        if not (full == self.folder or full.startswith(self.folder + os.sep)):
            return "DENIED: path escapes the corpus folder."
        try:
            with open(full, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError as e:
            return f"ERROR: {e}"
        start = max(1, int(start))
        end = min(int(end) if end else start + READ_LINE_LIMIT - 1,
                  start + READ_LINE_LIMIT - 1, len(lines))
        self.citations.add(f"{path}:{start}-{end}")
        body = "\n".join(f"{i}\t{l}" for i, l in enumerate(lines[start - 1:end], start=start))
        return body or "(empty range)"


def call_llm(prompt, timeout=240):
    cmd = shlex.split(os.environ.get("AGENTFLOW_LLM_CMD", "claude -p"))
    try:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        sys.exit(f"error: LLM command not found: {cmd[0]} (set AGENTFLOW_LLM_CMD)")
    except subprocess.TimeoutExpired:
        return None, "LLM call timed out"
    if proc.returncode != 0:
        return None, f"LLM exited {proc.returncode}: {proc.stderr.strip()[:500]}"
    return proc.stdout.strip(), None


def parse_action(text):
    """Extract the first valid JSON object from the model output."""
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "action" in obj:
            return obj
    return None


def build_prompt(task, history, force_finish=False):
    parts = [SYSTEM_PROMPT, f"\nTASK: {task}\n"]
    for i, (action, args, obs) in enumerate(history, 1):
        obs_shown = obs if len(obs) <= OBSERVATION_LIMIT else obs[:OBSERVATION_LIMIT] + "\n…(truncated)"
        parts.append(f"STEP {i}: {action}({json.dumps(args, ensure_ascii=False)})\nOBSERVATION:\n{obs_shown}\n")
    if force_finish:
        parts.append('You have reached the step limit. You MUST respond with action "finish" now, '
                     "reporting what you found (and what remains unknown).")
    parts.append("Respond with exactly one JSON object.")
    return "\n".join(parts)


def approval_gate(step):
    print(f"\n--- approval gate ---\nthought: {step.get('thought', '')}\n"
          f"action:  {step['action']}({json.dumps(step.get('args', {}), ensure_ascii=False)})",
          file=sys.stderr)
    answer = input("approve? [y]/n(feedback)/q(uit): ").strip().lower()
    if answer.startswith("q"):
        sys.exit("aborted by user")
    if answer.startswith("n"):
        return input("feedback for the agent: ").strip() or "Action rejected by the human reviewer."
    return None


def run(docs, task, max_steps=8, approve=False, verbose=False):
    tools = Tools(docs)
    dispatch = {"list_files": tools.list_files, "search_docs": tools.search_docs,
                "read_file": tools.read_file}
    history, trace = [], []
    parse_retry_used = False

    step_no = 0
    while step_no < max_steps + 1:  # +1 reserved for the forced finish
        step_no += 1
        force = step_no > max_steps
        raw, err = call_llm(build_prompt(task, history, force_finish=force))
        if err:
            history.append(("system", {}, f"ERROR: {err}"))
            trace.append({"step": step_no, "error": err})
            continue
        step = parse_action(raw)
        if step is None:
            if parse_retry_used:
                return None, trace, "model kept returning unparseable output"
            parse_retry_used = True
            history.append(("system", {}, "Your last reply was not valid JSON. "
                                          "Respond with exactly one JSON object."))
            continue

        action, args = step["action"], step.get("args", {}) or {}
        trace.append({"step": step_no, "thought": step.get("thought", ""),
                      "action": action, "args": args})
        if verbose:
            print(f"[{step_no}] {step.get('thought', '')}\n    -> {action}({args})", file=sys.stderr)

        if approve and action != "finish":
            feedback = approval_gate(step)
            if feedback:
                history.append((action, args, f"HUMAN FEEDBACK (action not executed): {feedback}"))
                continue

        if action == "finish":
            report = str(args.get("report", "")).strip()
            if not report:
                history.append((action, args, "ERROR: finish requires a non-empty report."))
                continue
            return report, trace, None

        fn = dispatch.get(action)
        obs = fn(**args) if fn else f"ERROR: unknown tool '{action}'."
        history.append((action, args, obs))
        trace[-1]["observation"] = obs[:2000]

    return None, trace, "step budget exhausted without a report"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", required=True, help="folder with the document corpus")
    p.add_argument("--task", required=True, help="question / analysis task")
    p.add_argument("--out", default=None, help="write the report to this file")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--approve", action="store_true", help="human-in-the-loop approval gate")
    p.add_argument("--trace", default=None, help="write the full step trace to this JSON file")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if not os.path.isdir(args.docs):
        sys.exit(f"error: not a folder: {args.docs}")

    report, trace, err = run(args.docs, args.task, max_steps=args.max_steps,
                             approve=args.approve, verbose=args.verbose)
    if args.trace:
        with open(args.trace, "w", encoding="utf-8") as f:
            json.dump(trace, f, ensure_ascii=False, indent=1)
    if err:
        sys.exit(f"error: {err}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"report written to {args.out}", file=sys.stderr)
    else:
        print(report)


if __name__ == "__main__":
    main()
