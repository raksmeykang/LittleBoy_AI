"""ComfyUI-compatible HTTP/WebSocket API gateway.

A ComfyUI frontend usually builds URLs from its own path, e.g. a frontend
served at ``/comfy/`` calls ``/comfy/api/prompt`` and ``/comfy/ws``. These
routes expose that surface from the LittleBoy AI backend: model discovery is
answered locally and execution/progress is forwarded to a running ComfyUI
server. Nothing here reimplements ComfyUI's inference.
"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from .. import comfyui as comfy
from ..config import Settings

router = APIRouter(tags=["comfyui-compatible-api"])

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
HOP_HEADERS = {
    "host", "connection", "content-length", "transfer-encoding", "accept-encoding",
    "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade",
}
WS_HANDSHAKE_HEADERS = {
    "sec-websocket-key", "sec-websocket-version", "sec-websocket-protocol",
    "sec-websocket-extensions", "origin",
}


def _base(settings: Settings) -> str:
    return settings.comfyui_url.strip().rstrip("/")


def _forward_headers(settings: Settings, headers: Any) -> dict[str, str]:
    result = {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}
    key = settings.comfyui_api_key.strip()
    if key:
        result["Authorization"] = f"Bearer {key}"
    return result


async def _upstream(
    request: Request,
    path: str,
    *,
    query: str | None = None,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    settings: Settings | None = None,
) -> tuple[httpx.Response | None, str]:
    settings = settings or request.app.state.settings
    if not settings.comfyui_enabled:
        return None, "ComfyUI bridge disabled in settings"
    suffix = f"?{query if query is not None else request.url.query}"
    url = f"{_base(settings)}/{path.lstrip('/')}{suffix if suffix != '?' else ''}"
    forward = headers if headers is not None else _forward_headers(settings, request.headers)
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None), follow_redirects=True) as client:
            response = await client.request(request.method, url, headers=forward, content=body)
        return response, ""
    except Exception as exc:  # noqa: BLE001 - upstream optional
        return None, f"{type(exc).__name__}: {exc}"


def _response(resp: httpx.Response) -> Response:
    headers = {
        key: value
        for key, value in resp.headers.items()
        if key.lower() not in HOP_HEADERS | {"content-encoding"}
    }
    return Response(content=resp.content, status_code=resp.status_code, headers=headers)


def _error(message: str, status: int = 503) -> JSONResponse:
    return JSONResponse(
        {"error": message, "hint": "Start ComfyUI or set comfyui_url in Settings."},
        status_code=status,
    )


def _json(payload: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(payload, status_code=status)


def _merge_lists(upstream: Any, local: list[str]) -> list[str]:
    values = [str(item) for item in upstream if isinstance(item, str)] if isinstance(upstream, list) else []
    for item in local:
        if item not in values:
            values.append(item)
    return values


def _merge_folder_info(upstream: Any, settings: Settings) -> list[dict[str, Any]]:
    values = [item for item in upstream if isinstance(item, dict)] if isinstance(upstream, list) else []
    known = {item.get("name") for item in values}
    for item in comfy.folder_info(settings):
        if item["name"] not in known:
            values.append(item)
    return values


def _merge_model_files(upstream: Any, folder: str, settings: Settings) -> list[dict[str, Any]]:
    values = [item for item in upstream if isinstance(item, dict)] if isinstance(upstream, list) else []
    known = {item.get("name") for item in values}
    for name in comfy.scan_folder(settings, folder):
        if name not in known:
            values.append(comfy.file_info(settings, folder, name))
    return values


def _merge_object_info(upstream: Any, local: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = dict(upstream) if isinstance(upstream, dict) else {}
    for node_name, node in local.items():
        if node_name not in result:
            result[node_name] = node
            continue
        existing = result[node_name]
        required = existing.get("input", {}).get("required", {})
        for key, spec in node.get("input", {}).get("required", {}).items():
            if not isinstance(spec, list) or not spec or not isinstance(spec[0], list):
                continue
            local_values = spec[0]
            current = required.get(key)
            if isinstance(current, list) and current and isinstance(current[0], list):
                for value in local_values:
                    if value not in current[0]:
                        current[0].append(value)
            else:
                required[key] = [local_values]
    return result


async def _local_fallback(path: str, request: Request, settings: Settings) -> Response | None:
    """Answer read-only model discovery endpoints when ComfyUI is not running."""
    parts = [part for part in path.split("/") if part]
    last = parts[-1] if parts else ""
    first = parts[0] if parts else ""

    if path == "status" and request.method == "GET":
        return _json(comfy.status(settings))

    if path == "models" and request.method == "GET":
        return _json(comfy.FOLDERS)
    if first == "models" and len(parts) == 2 and request.method == "GET":
        folder = parts[1]
        if not comfy.valid_folder(folder):
            return _json({"detail": "Not found"}, 404)
        return _json(comfy.scan_folder(settings, folder))

    if path == "experiment/models" and request.method == "GET":
        return _json([item for item in comfy.folder_info(settings) if item["name"] != "configs"])
    if first == "experiment" and len(parts) == 3 and parts[1] == "models" and request.method == "GET":
        folder = parts[2]
        if not comfy.valid_folder(folder):
            return _json({"detail": "Not found"}, 404)
        files = [comfy.file_info(settings, folder, name) for name in comfy.scan_folder(settings, folder)]
        return _json(files)

    if path == "embeddings" and request.method == "GET":
        return _json(comfy.embeddings(settings))
    if path == "features" and request.method == "GET":
        return _json({})
    if path == "extensions" and request.method == "GET":
        return _json([])
    if path == "workflow_templates" and request.method == "GET":
        return _json({})
    if path == "default_workflow" and request.method == "GET":
        return _json({})
    if path == "system_stats" and request.method == "GET":
        return _json({"system": {"comfyui_bridge": "littleboy-ai"}, "devices": []})
    if path == "object_info" and request.method == "GET":
        return _json(comfy.local_object_info(settings))
    if first == "object_info" and len(parts) == 2 and request.method == "GET":
        info = comfy.local_object_info(settings).get(parts[1])
        return _json(info) if info else _json({"detail": "Not found"}, 404)

    if path == "prompt" and request.method == "GET":
        return _json({"exec_info": {"queue_remaining": 0}})
    if path == "history" and request.method == "GET":
        return _json({})
    if first == "history" and len(parts) == 2 and request.method == "GET":
        return _json({})
    if path == "queue" and request.method == "GET":
        return _json({"queue_running": [], "queue_pending": []})

    if last == "view" and request.method == "GET":
        return await _view_response(request, settings)

    return None


@router.api_route(
    "/comfy/api/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def comfy_api(path: str, request: Request) -> Response:
    settings = request.app.state.settings
    clean = path.strip("/")
    # Launcher-only status is not a ComfyUI route; answer it before proxying.
    if clean == "status" and request.method == "GET":
        return _json(comfy.status(settings))
    body = await request.body() if request.method not in {"GET", "HEAD", "OPTIONS"} else None
    upstream, error = await _upstream(request, clean, body=body, settings=settings)

    if upstream is not None and upstream.status_code in {404, 405}:
        fallback = await _local_fallback(clean, request, settings)
        if fallback is not None:
            return fallback

    if upstream is not None:
        content_type = upstream.headers.get("content-type", "")
        try:
            payload = upstream.json() if "json" in content_type else None
        except ValueError:
            payload = None

        if clean == "models" and request.method == "GET" and isinstance(payload, list):
            return _json(_merge_lists(payload, comfy.FOLDERS))
        if clean.startswith("models/") and request.method == "GET" and isinstance(payload, list):
            folder = clean.split("/", 1)[1]
            return _json(_merge_lists(payload, comfy.scan_folder(settings, folder)))
        if clean == "experiment/models" and request.method == "GET" and isinstance(payload, list):
            return _json(_merge_folder_info(payload, settings))
        if clean.startswith("experiment/models/") and request.method == "GET" and isinstance(payload, list):
            folder = clean.split("/", 2)[2]
            return _json(_merge_model_files(payload, folder, settings))
        if clean == "object_info" and request.method == "GET" and isinstance(payload, dict):
            return _json(_merge_object_info(payload, comfy.local_object_info(settings)))
        if clean == "embeddings" and request.method == "GET" and isinstance(payload, list):
            return _json(_merge_lists(payload, comfy.embeddings(settings)))
        return _response(upstream)

    fallback = await _local_fallback(clean, request, settings)
    if fallback is not None:
        return fallback
    return _error(f"ComfyUI request failed: {error}")


@router.get("/comfy/api")
async def comfy_api_root(request: Request) -> Response:
    return _error("ComfyUI API root is not a valid endpoint", 404)


@router.get("/comfy/view")
@router.get("/comfy/api/view")
async def comfy_view(request: Request) -> Response:
    settings = request.app.state.settings
    query = request.url.query
    response, error = await _upstream(request, "view", query=query, settings=settings)
    if response is not None:
        return _response(response)
    return await _view_response(request, settings, error=error)


async def _view_response(request: Request, settings: Settings, *, error: str = "") -> Response:
    filename = request.query_params.get("filename", "")
    subfolder = request.query_params.get("subfolder", "")
    kind = request.query_params.get("type", "output")
    path = comfy.resolve_media(settings, filename, subfolder, kind)
    if not path:
        return _error(error or "Image not found", 404)
    return FileResponse(path, media_type=comfy.media_type(path))


def _rewrite_html(text: str) -> str:
    for prefix in ("assets", "scripts", "styles", "extensions", "api", "view", "ws"):
        text = text.replace(f'"/{prefix}', f'"/comfy/{prefix}')
        text = text.replace(f"'/{prefix}", f"'/comfy/{prefix}")
    return text


@router.get("/comfy")
async def comfy_redirect() -> RedirectResponse:
    return RedirectResponse("/comfy/", status_code=302)


@router.get("/comfy/")
async def comfy_index() -> Response:
    page = STATIC_DIR / "comfy.html"
    if page.is_file():
        return FileResponse(page, media_type="text/html")
    return HTMLResponse("<h1>ComfyUI bridge</h1><p>Static frontend is missing.</p>")


@router.get("/comfy/ui")
@router.get("/comfy/ui/")
async def comfy_upstream_frontend(request: Request) -> Response:
    """Proxy ComfyUI's own frontend with URLs rewritten to this gateway.

    The frontend derives its API base from the page path, so serving it at
    ``/comfy/ui`` makes it call ``/comfy/api/...`` and ``/comfy/ws``.
    """
    settings = request.app.state.settings
    response, error = await _upstream(request, "", query="", settings=settings)
    if response is not None and "html" in response.headers.get("content-type", ""):
        return HTMLResponse(
            _rewrite_html(response.text),
            status_code=response.status_code,
            headers={"Cache-Control": "no-store"},
        )
    if response is not None:
        return _response(response)
    return _error(f"ComfyUI frontend unavailable: {error}")


@router.api_route(
    "/comfy/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def comfy_assets(path: str, request: Request) -> Response:
    clean = path.strip("/")
    if not clean or clean.startswith(("api/", "ws", "view")):
        return _error("Not found", 404)
    settings = request.app.state.settings
    body = await request.body() if request.method not in {"GET", "HEAD", "OPTIONS"} else None
    response, error = await _upstream(request, clean, body=body, settings=settings)
    if response is not None:
        if "html" in response.headers.get("content-type", ""):
            return HTMLResponse(
                _rewrite_html(response.text),
                status_code=response.status_code,
                headers={"Cache-Control": "no-store"},
            )
        return _response(response)

    local = (STATIC_DIR / clean).resolve()
    try:
        local.relative_to(STATIC_DIR.resolve())
    except ValueError:
        local = STATIC_DIR / "__invalid__"
    if request.method == "GET" and local.is_file():
        return FileResponse(local)
    return _error(f"ComfyUI asset request failed: {error}")


@router.websocket("/comfy/ws")
async def comfy_websocket(websocket: WebSocket) -> None:
    settings = websocket.app.state.settings
    await websocket.accept()
    query = websocket.query_params
    base = _base(settings).replace("https://", "wss://").replace("http://", "ws://")
    url = f"{base}/ws"
    if query:
        url += f"?{urlencode(dict(query))}"

    try:
        import websockets
    except ImportError:
        await websocket.send_json({"type": "error", "error": "Install websockets to proxy ComfyUI events."})
        await websocket.close()
        return

    if not settings.comfyui_enabled:
        await websocket.send_json({"type": "error", "error": "ComfyUI bridge disabled in settings."})
        await websocket.close()
        return

    # The browser's own handshake headers are for this connection only; sending
    # them upstream makes websockets reject the duplicated Sec-WebSocket-Key.
    headers = _forward_headers(settings, {
        key: value for key, value in websocket.headers.items()
        if key.lower() not in WS_HANDSHAKE_HEADERS
    })
    signature = inspect.signature(websockets.connect).parameters
    connect_kwargs: dict[str, Any] = {"open_timeout": 5}
    # websockets >=14 renamed extra_headers to additional_headers.
    if "additional_headers" in signature:
        connect_kwargs["additional_headers"] = headers
    else:
        connect_kwargs["extra_headers"] = headers
    if "proxy" in signature:
        connect_kwargs["proxy"] = None  # local gateway should not use HTTP_PROXY

    try:
        async with websockets.connect(url, **connect_kwargs) as upstream:
            async def client_to_upstream() -> None:
                async for message in websocket.iter_text():
                    await upstream.send(message)

            async def upstream_to_client() -> None:
                async for message in upstream:
                    if isinstance(message, bytes):
                        await websocket.send_bytes(message)
                    else:
                        await websocket.send_text(message)

            tasks = [asyncio.create_task(client_to_upstream()), asyncio.create_task(upstream_to_client())]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                if not task.cancelled() and task.exception():
                    raise task.exception()
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as exc:  # noqa: BLE001
        try:
            await websocket.send_json({"type": "error", "error": f"ComfyUI WebSocket failed: {exc}"})
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass
