"""Offline checks of the failure handling in my_agent.py (no model, no network).

1. validate() on hand-written tool calls with bad and good arguments.
2. The agent loop with a scripted fake model: an invalid call that is then
   repaired, a repeated call, and a run that hits the step limit.

The fake runs use a stub search tool, keep no memory file and write no traces.

    python3 offline_checks.py > results/offline-checks.txt
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import my_agent
from lab6lib.client import Reply, ToolCall


def check_validate() -> None:
    print("== 1. validate() on hand-written calls")
    cases = [
        ("search_arxiv", {"query": "Attention Is All You Need", "max_results": "three"}),
        ("search_arxiv", {"query": "Attention Is All You Need", "max_results": 9}),
        ("search_arxiv", {"query": "Attention Is All You Need", "max_results": 0}),
        ("search_arxiv", {"query": "Attention Is All You Need", "max_results": True}),
        ("search_arxiv", {"max_results": 3}),
        ("search_arxiv", {"query": "   "}),
        ("search_arxiv", {"query": 42}),
        ("search_arxiv", {"query": "x", "year": 2017}),
        ("search_arxiv", "not an object"),
        ("search_books", {"query": "x"}),
        ("search_arxiv", {"query": "Attention Is All You Need", "max_results": "1"}),
        ("search_arxiv", {"query": "Attention Is All You Need", "max_results": 3}),
        ("search_web", {"query": "Not A Real Paper q7w8e9r0"}),
    ]
    for name, arguments in cases:
        problem = my_agent.validate(name, arguments)
        print(f"{name} {arguments!r}\n    -> {problem or 'valid'}")


class FakeTracer:
    """Records the stop reason instead of writing a trace file."""

    def __init__(self, script: str) -> None:
        self.stop_reason = None
        self.answer = None

    def begin(self, query: str) -> None:
        pass

    def generation(self, step, reply, messages) -> None:
        pass

    def tool(self, step, name, arguments, observation, chosen_by) -> None:
        first_line = observation.splitlines()[1] if "\n" in observation else observation
        print(f"    step {step}: {name} {arguments!r} -> {first_line}")

    def finish(self, stop_reason: str, answer: str) -> None:
        self.stop_reason, self.answer = stop_reason, answer


def fake_search(name, arguments):
    return {"text": f"(stub result for {arguments['query']!r})", "papers": []}


def run_scripted(title: str, calls: list[list[tuple[str, dict]]]) -> None:
    """Run my_agent.main() with a model that returns the given tool calls in order."""
    replies = iter(
        [Reply(content="", tool_calls=[ToolCall(id=f"c{i}{j}", name=n, arguments=a)
                                        for j, (n, a) in enumerate(step)],
               message={"role": "assistant", "content": ""})
         for i, step in enumerate(calls)]
        + [Reply(content="final answer", message={"role": "assistant", "content": "final answer"})]
    )
    tracers = []

    def make_tracer(script):
        tracers.append(FakeTracer(script))
        return tracers[-1]

    my_agent.chat = lambda messages, tools=None: next(replies)
    my_agent.run_tool = fake_search
    my_agent.Tracer = make_tracer
    my_agent.show_answer = lambda text: None
    print(f"== {title}")
    sys.argv = ["my_agent.py", "Some Paper Title"]
    my_agent.main()
    print(f"    stop_reason: {tracers[-1].stop_reason}, answer: {tracers[-1].answer!r}")


def main() -> None:
    check_validate()
    my_agent.MEMORY_PATH = Path(tempfile.mkdtemp()) / "memory.json"
    a = ("search_arxiv", {"query": "Some Paper Title"})
    run_scripted("2. invalid argument, then repaired", [
        [("search_arxiv", {"query": "Some Paper Title", "max_results": 9})],
        [a],
    ])
    run_scripted("3. repeated call", [[a], [a]])
    run_scripted("4. step limit (4 different calls)", [
        [("search_arxiv", {"query": f"Some Paper Title {i}"})] for i in range(1, 5)
    ])


if __name__ == "__main__":
    main()
