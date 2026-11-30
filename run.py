#!/usr/bin/env python3
"""Start the assistant on this computer. Needs Python 3.9 or newer and nothing else."""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

if sys.version_info < (3, 9):
    sys.exit("Python 3.9 or newer is required.")

from app import __version__
from app.agent import Agent
from app.assistant import Assistant
from app.config import ConfigError, load_brand, load_settings
from app.database import DatabaseError, LeaveDatabase
from app.knowledge import load_policy
from app.llm import OpenRouterClient
from app.server import HOST, AppServer

CHECK_QUESTION = "How many annual leave days do I get?"
AGENT_CHECK_QUESTION = "How many annual leave days do I have left?"


def build_assistant(settings, brand, use_ai: bool = True) -> Assistant:
    client = OpenRouterClient(settings) if use_ai and settings.ai_available else None
    return Assistant(load_policy(), brand["name"], client, settings.max_ai_calls)


def load_records(path) -> tuple[LeaveDatabase | None, str]:
    """The leave database and a line for the start-up message. The app runs without it."""
    if not path.is_file():
        return None, f"Leave records: off. No database found at {path}."
    try:
        records = LeaveDatabase(path)
    except DatabaseError as error:
        return None, f"Leave records: off. {error}"
    return records, "Leave records: on, with a demo sign-in that has no password."


def agent_check(agent: Agent) -> int:
    """One live tool-calling question for the first demo employee."""
    if not agent_ready(agent):
        return 2
    employee = agent.database.directory()[0]
    print(f"Sending a paid test question as {employee['full_name']}: {AGENT_CHECK_QUESTION}")
    print("This usually needs two or more model calls.")
    answer = agent.ask(AGENT_CHECK_QUESTION, employee_id=employee["employee_id"], use_ai=True)
    details = answer.trace.get("agent", {})
    print(f"mode: {answer.mode}")
    for step in details.get("steps", []):
        print(f"tool: {step['tool']} ({'ok' if step['ok'] else 'failed'}) {step['summary']}")
    print(f"usage: {details.get('usage')}")
    print(answer.text.encode("ascii", "replace").decode())
    for note in answer.notes:
        print(f"note: {note}")
    return 0 if answer.mode == "ai" else 1


def agent_ready(agent: Agent) -> bool:
    if agent.database is None:
        print("Leave records are off, so there is nothing for the agent check to read.")
        return False
    if not agent.assistant.ai_available:
        print("No OpenRouter key found. Add OPENROUTER_API_KEY to the .env file first.")
        return False
    return True


def live_check(assistant: Assistant) -> int:
    if not assistant.ai_available:
        print("No OpenRouter key found. Add OPENROUTER_API_KEY to the .env file first.")
        return 2
    print(f"Sending one paid test question: {CHECK_QUESTION}")
    answer = assistant.ask(CHECK_QUESTION, use_ai=True)
    print(f"mode: {answer.mode}")
    print(f"citations: {', '.join(answer.citations)}")
    print(answer.text.encode("ascii", "replace").decode())
    for note in answer.notes:
        print(f"note: {note}")
    return 0 if answer.mode == "ai" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the HR policy assistant locally.")
    parser.add_argument("--port", type=int, help="port to use (default: first free port from 8000)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--no-ai", action="store_true", help="ignore any API key and use policy text only")
    parser.add_argument("--check", action="store_true", help="send one live AI question and exit")
    parser.add_argument(
        "--check-agent", action="store_true", help="run one live AI agent question with tools and exit"
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        brand = load_brand()
        assistant = build_assistant(settings, brand, use_ai=not args.no_ai)
        records, records_line = load_records(settings.leave_db)
        agent = Agent(assistant, records)
    except (ConfigError, OSError, ValueError) as error:
        print(f"Cannot start: {error}")
        return 2

    if args.check:
        return live_check(assistant)
    if args.check_agent:
        return agent_check(agent)

    ports = [args.port] if args.port is not None else range(8000, 8011)
    server = None
    for port in ports:
        try:
            server = AppServer(port, assistant, brand, model=settings.model, agent=agent)
            break
        except (OSError, OverflowError):
            continue
    if server is None:
        print("Could not open a port. Close the other program or run: python run.py --port 8050")
        return 2

    url = f"http://{HOST}:{server.server_address[1]}"
    print(f"{brand['name']} {__version__} is running at {url}")
    print(f"Quality playbook: {url}/playbook")
    if assistant.ai_available:
        print(
            f"AI wording: available ({settings.model}, up to {settings.max_ai_calls} calls this session). "
            "It is off until you switch it on in the app."
        )
    else:
        print("AI wording: off. Answers show the policy wording and cost nothing.")
    print(records_line)
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
