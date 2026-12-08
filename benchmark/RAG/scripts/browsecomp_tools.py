# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0

"""Serve the five BrowseComp retrieval tools from a local OpenViking workspace."""

import argparse
import os
import sqlite3
import subprocess
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import unquote

ROOT = "viking://resources/browsecomp-gold-full"
TOOLS = ("find", "grep", "list", "read", "search")


def checkout_revision() -> str:
    repo = Path(__file__).resolve().parents[3]
    for package, directory in (
        ("openviking", repo),
        ("openviking_cli", repo),
        ("openviking_sdk", repo / "sdk/python"),
        ("vikingbot", repo / "bot"),
    ):
        spec = find_spec(package)
        if (
            spec is None
            or not spec.origin
            or not Path(spec.origin).resolve().is_relative_to(directory / package)
        ):
            raise RuntimeError(f"Load {package} from {directory} via PYTHONPATH")
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()


def scope(uri: str) -> str:
    uri = uri.rstrip("/")
    if uri in {"", "viking:", "viking://resources"}:
        return ROOT
    if uri != ROOT and not uri.startswith(ROOT + "/"):
        raise ValueError(f"Expected a URI under {ROOT}")
    path = uri[len(ROOT) :]
    while True:
        if "\\" in path or "\x00" in path or {".", ".."}.intersection(path.split("/")):
            raise ValueError("Invalid resource path")
        decoded = unquote(path)
        if decoded == path:
            return uri
        path = decoded


def scoped(name, handler):
    @wraps(handler)
    async def call(**kwargs):
        if name in {"find", "search"}:
            kwargs["target_uri"] = scope(kwargs.get("target_uri", ""))
            if kwargs.get("mode") == "context":
                raise ValueError("Use list mode for this benchmark")
        elif name == "read":
            for key in ("uri", "uris"):
                value = kwargs.get(key)
                if value is not None:
                    kwargs[key] = (
                        [scope(v) for v in value] if isinstance(value, list) else scope(value)
                    )
        else:
            kwargs["uri"] = scope(kwargs.get("uri", ""))
        return await handler(**kwargs)

    return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--port", type=int, default=1944)
    args = parser.parse_args()
    os.environ["OPENVIKING_CONFIG_FILE"] = str(args.config.resolve(strict=True))

    import uvicorn
    from starlette.responses import Response

    from openviking.server.app import create_worker_app
    from openviking.server.mcp_endpoint import mcp

    for tool in mcp._tool_manager.list_tools():
        if tool.name in TOOLS:
            tool.fn = scoped(tool.name, tool.fn)
        else:
            mcp.remove_tool(tool.name)
    if {t.name for t in mcp._tool_manager.list_tools()} != set(TOOLS):
        raise RuntimeError("Incomplete BrowseComp tool registry")
    app = create_worker_app()

    from openviking_cli.utils.config import get_openviking_config

    snapshot = get_openviking_config().storage.agfs.grep_snapshot
    info = {"revision": checkout_revision(), "resource": ROOT}
    if snapshot:
        if snapshot.resource != ROOT.rsplit("/", 1)[1]:
            raise ValueError(f"Expected a snapshot of {ROOT}")
        with sqlite3.connect(
            Path(snapshot.file).resolve(strict=True).as_uri() + "?mode=ro", uri=True
        ) as db:
            info["snapshot_generation"] = db.execute("SELECT generation FROM snapshot").fetchone()[
                0
            ]
        info["grep_mode"] = snapshot.mode

    @app.get("/benchmark-info")
    async def benchmark_info():
        return info

    @app.middleware("http")
    async def benchmark_routes(request, call_next):
        if request.url.path.rstrip("/") not in {"/mcp", "/ready", "/health", "/benchmark-info"}:
            return Response(status_code=404)
        return await call_next(request)

    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
