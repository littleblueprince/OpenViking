# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0

"""Run VikingBot on selected questions against the fixed BrowseComp MCP service."""

import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from browsecomp_tools import ROOT, TOOLS, checkout_revision

PROMPT = (
    f"Use only the knowledge base at {ROOT} to answer the question. "
    "Give a concise answer and cite the supporting Viking URI(s). "
    "If the evidence is insufficient, say so."
)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


async def run(args):
    os.environ["OPENVIKING_CONFIG_FILE"] = str(args.config.resolve(strict=True))
    from vikingbot.bus.events import InboundMessage
    from vikingbot.bus.queue import MessageBus
    from vikingbot.cli.commands import _init_bot_data, prepare_agent_loop
    from vikingbot.config.loader import ensure_config
    from vikingbot.config.schema import MCPServerConfig, SessionKey
    from vikingbot.session.manager import SessionManager
    from vikingbot.utils.session_paths import portable_session_name

    questions_file = args.questions.read_bytes()
    questions = json.loads(questions_file)
    ids = args.ids or list(questions)
    if len(set(ids)) != len(ids) or any(
        not qid.isdecimal() or not isinstance(questions.get(qid), str) or not questions[qid].strip()
        for qid in ids
    ):
        raise ValueError("Expected distinct numeric IDs from the questions file")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = ensure_config(args.config.resolve())
    # All benchmark retrieval goes through the scoped MCP server.
    cfg.ov_server.server_url = ""
    cfg.storage_workspace = str(out)
    cfg.agents.max_tool_iterations = args.max_iterations
    cfg.tools.mcp_servers = {
        "": MCPServerConfig(
            url=f"http://127.0.0.1:{args.port}/mcp",
            enabled_tools=list(TOOLS),
            tool_timeout=60,
        )
    }
    _init_bot_data(cfg)
    sessions = SessionManager(cfg.bot_data_path)
    loop = prepare_agent_loop(cfg, MessageBus(), sessions, cron=None, quiet=True, eval=True)
    for name in loop.tools.tool_names:
        loop.tools.unregister(name)
    try:
        await loop._connect_mcp()
        if set(loop.tools.tool_names) != {"mcp__" + name for name in TOOLS}:
            raise RuntimeError(f"Unexpected MCP registry: {loop.tools.tool_names}")
        import httpx

        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.get(f"http://127.0.0.1:{args.port}/benchmark-info")
            response.raise_for_status()
            service = response.json()
        revision = checkout_revision()
        if service["revision"] != revision or service["resource"] != ROOT:
            raise RuntimeError(f"Benchmark service differs from runner: {service}")
        save(
            out / "manifest.json",
            {
                "revision": revision,
                "service": service,
                "model": loop.model,
                "tools": sorted(loop.tools.tool_names),
                "prompt": PROMPT,
                "url": cfg.tools.mcp_servers[""].url,
                "max_iterations": loop.max_iterations,
                "questions_sha256": hashlib.sha256(questions_file).hexdigest(),
                "ids": ids,
            },
        )
        for qid in ids:
            key = SessionKey(type="cli", channel_id="", chat_id=f"browsecomp-{qid}")
            start = time.monotonic()
            reply = await loop._process_message(
                InboundMessage(
                    sender_id="default",
                    session_key=key,
                    content=f"{PROMPT}\n\nQuestion: {questions[qid]}",
                )
            )
            path = sessions.sessions_dir / f"{portable_session_name(key)}.jsonl"
            save(
                out / f"{qid}.json",
                {
                    "id": qid,
                    "question": questions[qid],
                    "answer": reply.content,
                    "iterations": reply.iteration,
                    "usage": reply.token_usage,
                    "seconds": round(time.monotonic() - start, 2),
                    "session": str(path.relative_to(out)),
                },
            )
            if not path.is_file() or not reply.content or not reply.content.strip():
                raise RuntimeError(f"Missing answer or raw session for {qid}")
            print(f"{qid}: {reply.iteration} iterations, session {path}", flush=True)
    finally:
        await loop.close_mcp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--questions", required=True, type=Path, help="JSON object mapping IDs to question text"
    )
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--ids", nargs="+", help="Question IDs (default: all in input order)")
    parser.add_argument("--port", type=int, default=1944)
    parser.add_argument("--max-iterations", type=int, default=30)
    asyncio.run(run(parser.parse_args()))
