import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.kb.retriever import KBRetriever
from src.tools.order_lookup import OrderLookupService
from src.agent.session_manager import SessionManager
from src.observability.logger import StructuredTurnLogger

KB_DIR = os.path.join(BASE_DIR, "knowledge-base")
ORDERS_FILE = os.path.join(BASE_DIR, "data", "orders.json")

def start_cli(debug_mode: bool = False, session_id: str = "cli_session"):
    print("=" * 70)
    print(" Aster & Row Support Agent — Interactive CLI")
    print(" Type your questions, 'reset' to clear conversation, or 'exit' to quit.")
    if debug_mode:
        print(" [DEBUG MODE ENABLED] Trace details will be displayed on each turn.")
    print("=" * 70 + "\n")

    retriever = KBRetriever(KB_DIR)
    order_service = OrderLookupService(ORDERS_FILE)
    logger = StructuredTurnLogger()
    manager = SessionManager(retriever, order_service, logger=logger)

    while True:
        try:
            user_input = input("\nCustomer > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "q"):
            print("Thank you for contacting Aster & Row support. Goodbye!")
            break

        if user_input.lower() in ("reset", "clear"):
            manager.clear_session(session_id)
            print("Session history cleared.")
            continue

        sess_id, result = manager.process_message(user_input, session_id=session_id)

        if debug_mode:
            print("\n" + logger.format_debug_summary(sess_id, result.trace) + "\n")

        print("\nAgent:")
        print(f"{result.response}\n")

        if result.citations:
            cited_str = ", ".join([f"{c['filename']}" + (f" ({c['heading']})" if c['heading'] else "") for c in result.citations])
            print(f"[Sources: {cited_str}]")

        if result.handoff_recommended:
            print("[Status: Human Specialist Handoff Recommended]")

def main():
    parser = argparse.ArgumentParser(description="Aster & Row AI Support Agent CLI")
    parser.add_argument("--debug", action="store_true", help="Enable turn trace debugging")
    parser.add_argument("--session", type=str, default="cli_session", help="Session ID")
    args = parser.parse_args()

    start_cli(debug_mode=args.debug, session_id=args.session)

if __name__ == "__main__":
    main()
