"""
Slack bot entry point for the Business Employee Agent.
Run with: python slack_bot.py
Deploy with: Procfile → web: python slack_bot.py
"""
import os
import re
import logging
import threading
from flask import Flask, request as flask_request
from slack_bolt import App
from slack_bolt.adapter.flask import SlackRequestHandler
from langchain_core.messages import HumanMessage
from agent import agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

slack_app = App(
    token=os.environ["SLACK_BOT_TOKEN"],
    signing_secret=os.environ["SLACK_SIGNING_SECRET"],
)
handler = SlackRequestHandler(slack_app)
flask_app = Flask(__name__)


def _run_agent(text: str, thread_id: str, reply_fn):
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=text)]},
            config=config,
        )
        response = result["messages"][-1].content
    except Exception:
        logger.exception("Agent error for thread %s", thread_id)
        response = "Sorry, I ran into an error processing your request. Please try again."
    reply_fn(response)


@slack_app.event("app_mention")
def handle_mention(event, say):
    text = re.sub(r"<@[A-Z0-9]+>\s*", "", event.get("text", "")).strip()
    if not text:
        say("How can I help you?", thread_ts=event["ts"])
        return

    channel = event["channel"]
    # Use thread_ts if already in a thread; otherwise start one from this message
    thread_ts = event.get("thread_ts", event["ts"])
    thread_id = f"{channel}_{thread_ts}"

    threading.Thread(
        target=_run_agent,
        args=(text, thread_id, lambda r: say(text=r, thread_ts=thread_ts)),
        daemon=True,
    ).start()


@slack_app.event("message")
def handle_dm(event, say):
    # Ignore bot messages and non-DM channels
    if event.get("subtype") or event.get("bot_id"):
        return
    if event.get("channel_type") != "im":
        return

    text = event.get("text", "").strip()
    if not text:
        return

    # One persistent memory session per user DM
    thread_id = f"dm_{event['user']}"

    threading.Thread(
        target=_run_agent,
        args=(text, thread_id, say),
        daemon=True,
    ).start()


@flask_app.route("/slack/events", methods=["POST"])
def slack_events():
    return handler.handle(flask_request)


@flask_app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}, 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    logger.info("Starting Business Employee Agent Slack bot on port %d", port)
    flask_app.run(host="0.0.0.0", port=port)
