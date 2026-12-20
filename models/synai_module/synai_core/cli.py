"""Run the chemistry agent from a terminal or a local message file."""
import argparse
import json
import os
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(prog="python run.py --task qa", description="HEC-SynAI chemistry assistant")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-q", "--question", help="Chemistry question or task")
    source.add_argument("-c", "--context_messages", type=Path, help="JSON messages ending in a user turn")
    parser.add_argument("-o", "--output", type=Path, help="Save the conversation as JSON")
    parser.add_argument("-m", "--model_name", default=os.getenv("SYN_AI_MODEL_NAME", "DeepSeek-v4-flash"))
    parser.add_argument("-p", "--pop_first", action="store_true", help="Skip the first exchange")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    messages = ([{"role": "user", "content": args.question}] if args.question is not None
                else json.loads(args.context_messages.read_text(encoding="utf-8-sig")))
    if not isinstance(messages, list) or not messages or messages[-1].get("role") != "user":
        parser.error("Expected a message list ending in a user turn")
    if messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": "You are a medicinal chemistry assistant."})

    from .agent import SynAIAgent
    from .security_patch import apply_prompt_patch
    agent = apply_prompt_patch(SynAIAgent)(args.model_name)
    for text in agent.ask(messages, args.pop_first):
        print(text, end="", flush=True)
    print()
    if args.output:
        history = [messages[0], *agent.ctx_msg_prepd, {"role": "assistant", "content": agent.answer_content}]
        args.output.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
