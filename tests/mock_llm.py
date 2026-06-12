#!/usr/bin/env python3
"""Deterministic mock LLM for tests — replays a fixed ReAct sequence.

Reads the prompt from stdin (ignored except for counting calls via a state
file), prints one JSON action per call. Lets the full agent loop run with
zero API access.

State file path comes from $MOCK_STATE (default: /tmp/agentflow-mock-state).
"""

import json
import os
import sys

RESPONSES = [
    {"thought": "Search the corpus for the approval process and thresholds.",
     "action": "search_docs",
     "args": {"query": "invoice approval threshold sign-off", "k": 4}},
    {"thought": "The delegation matrix holds the sign-off levels — read it.",
     "action": "read_file",
     "args": {"path": "delegation-matrix.md", "start": 1, "end": 25}},
    {"thought": "I can answer with citations now.",
     "action": "finish",
     "args": {"report": (
         "# Invoice approval at Borek & Co.\n\n"
         "Invoices are digitized and registered within 24h, three-way matched, "
         "then approved by amount: up to 5,000 PLN a team lead approves "
         "(invoicing-policy.md:17-24); 5,000-50,000 PLN requires the CFO, and "
         "above 50,000 PLN the CFO plus one Board member jointly "
         "(delegation-matrix.md:5-9). Registering and approving the same "
         "invoice by one person is forbidden (invoicing-policy.md:21-23).\n\n"
         "## Sources\n"
         "- invoicing-policy.md:17-24\n"
         "- delegation-matrix.md:5-9\n")}},
]


def main():
    sys.stdin.read()  # consume the prompt; the mock ignores its content
    state_path = os.environ.get("MOCK_STATE", "/tmp/agentflow-mock-state")
    try:
        with open(state_path) as f:
            n = int(f.read().strip() or 0)
    except (OSError, ValueError):
        n = 0
    with open(state_path, "w") as f:
        f.write(str(n + 1))
    print(json.dumps(RESPONSES[min(n, len(RESPONSES) - 1)]))


if __name__ == "__main__":
    main()
