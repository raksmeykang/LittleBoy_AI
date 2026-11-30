#!/usr/bin/env python3
"""Native GTK app launcher for LittleBoy AI.

Manages the Kiri/Docker container through the small Rust CLI and embeds the
backend's PWA in a native WebKitGTK window. No external browser is involved.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
gi.require_version("WebKit2", "4.1")

from gi.repository import GdkPixbuf, Gio, GLib, Gtk, WebKit2  # noqa: E402

APP_NAME = "LittleBoy AI"
DEFAULT_URL = "http://127.0.0.1:8765/"
APP_ID = "ai.littleboy.launcher"


def launcher_binary() -> str:
    configured = os.environ.get("LITTLEBIT_LAUNCHER_BINARY", "")
    if configured and os.path.isfile(configured):
        return configured
    found = shutil.which("littleboy-ai") or ""
    return found


def icon_file() -> str:
    configured = os.environ.get("LITTLEBIT_ICON", "")
    if configured and os.path.isfile(configured):
        return configured
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon-192.png")


class LittleBoyApp(Gtk.Application):
    def __init__(self, url: str) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.FLAGS_NONE)
        self.url = url
        self.window: Gtk.ApplicationWindow | None = None
        self.webview: WebKit2.WebView | None = None
        self.status: Gtk.Label | None = None
        self.spinner: Gtk.Spinner | None = None
        self.start_button: Gtk.Button | None = None
        self.update_button: Gtk.Button | None = None
        self.update_available = False

    def do_activate(self) -> None:
        window = Gtk.ApplicationWindow(
            application=self,
            title=APP_NAME,
            default_width=1280,
            default_height=860,
            window_position=Gtk.WindowPosition.CENTER,
        )
        self.window = window

        icon = icon_file()
        if os.path.isfile(icon):
            try:
                window.set_icon(GdkPixbuf.Pixbuf.new_from_file(icon))
            except Exception:
                pass

        header = Gtk.HeaderBar()
        header.set_show_close_button(True)
        header.set_title(APP_NAME)
        header.set_subtitle("Kiri container · embedded PWA")

        start_button = Gtk.Button(label="Start")
        start_button.set_tooltip_text("Build/start the container and load the app")
        start_button.connect("clicked", self.on_start)
        self.start_button = start_button

        stop_button = Gtk.Button(label="Stop")
        stop_button.set_tooltip_text("Stop the backend container")
        stop_button.connect("clicked", self.on_stop)

        reload_button = Gtk.Button(label="Reload")
        reload_button.connect("clicked", self.on_reload)

        browser_button = Gtk.Button(label="Browser")
        browser_button.set_tooltip_text("Also open the UI in the default browser")
        browser_button.connect("clicked", self.on_browser)

        update_button = Gtk.Button(label="Check for update")
        update_button.set_tooltip_text("Check whether the container image needs rebuilding")
        update_button.connect("clicked", self.on_update)
        self.update_button = update_button

        header.pack_start(start_button)
        header.pack_start(stop_button)
        header.pack_start(reload_button)
        header.pack_end(browser_button)
        header.pack_end(update_button)

        self.status = Gtk.Label(label="Starting…")
        self.status.set_ellipsize(3)  # PANGO_ELLIPSIZE_END
        self.spinner = Gtk.Spinner()
        header.pack_end(self.spinner)
        header.pack_end(self.status)
        window.set_titlebar(header)

        content = WebKit2.UserContentManager()
        content.register_script_message_handler("littleboy")
        content.connect("script-message-received", self.on_script_message)
        self.webview = WebKit2.WebView.new_with_user_content_manager(content)
        settings = self.webview.get_settings()
        settings.set_property("enable-javascript", True)
        settings.set_property("enable-webgl", True)
        self.webview.load_uri(self.url)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.pack_start(self.webview, True, True, 0)
        window.add(box)
        window.show_all()

        self.spinner.start()
        threading.Thread(target=self.run_cli, args=("start",), daemon=True).start()

    def set_status(self, text: str, busy: bool = False) -> None:
        if self.status is not None:
            self.status.set_label(text)
        if self.spinner is not None:
            if busy:
                self.spinner.start()
            else:
                self.spinner.stop()
        if self.start_button is not None:
            self.start_button.set_sensitive(not busy)
        if self.update_button is not None:
            self.update_button.set_sensitive(not busy)

    def respond_js(self, token: str, result: dict) -> bool:
        """Resolve a window.littleboyHost promise from the embedded page."""
        if self.webview is None or not token.isalnum():
            return False
        payload = json.dumps(result)
        self.webview.run_javascript(
            f"if (window.littleboyResolve_{token}) window.littleboyResolve_{token}({payload});"
        )
        return False

    @staticmethod
    def message_payload(message: object) -> dict:
        """Unpack a WebKit script message into the JSON object sent by app.js."""
        try:
            if hasattr(message, "get_js_value"):
                text = message.get_js_value().to_json(0)
                data = json.loads(text)
                return data if isinstance(data, dict) else {}
            value = message.get_parameters()  # type: ignore[attr-defined]
            if hasattr(value, "unpack"):
                value = value.unpack()
            if isinstance(value, str):
                return json.loads(value)
            if isinstance(value, (list, tuple)):
                for item in reversed(value):
                    if isinstance(item, dict):
                        return item
                    if isinstance(item, str) and item.startswith("{"):
                        return json.loads(item)
            if isinstance(value, dict):
                return value
        except Exception:  # noqa: BLE001 - malformed messages are ignored
            pass
        return {}

    def on_script_message(self, _content: object, message: object) -> None:
        payload = self.message_payload(message)
        action = str(payload.get("action") or "")
        token = str(payload.get("token") or "")
        if action == "pickDirectory":
            self.pick_directory(str(payload.get("kind") or "llm"), token)
        elif action == "mountDirectory":
            threading.Thread(
                target=self.mount_directory,
                args=(str(payload.get("kind") or "llm"), str(payload.get("path") or ""), token),
                daemon=True,
            ).start()

    def pick_directory(self, kind: str, token: str) -> None:
        title = "Choose ComfyUI models folder" if kind == "media" else "Choose LLM models folder"
        dialog = Gtk.FileChooserDialog(
            title=title,
            parent=self.window,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
            buttons=(
                Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL,
                Gtk.STOCK_OPEN, Gtk.ResponseType.ACCEPT,
            ),
        )
        dialog.set_modal(True)
        response = dialog.run()
        path = dialog.get_filename() if response == Gtk.ResponseType.ACCEPT else ""
        dialog.destroy()
        GLib.idle_add(self.respond_js, token, {"path": path or ""})

    def mount_directory(self, kind: str, path: str, token: str) -> None:
        binary = launcher_binary()
        if not binary or not path:
            GLib.idle_add(self.respond_js, token, {"error": "Launcher or directory path missing"})
            return
        flag = "--media-dir" if kind == "media" else "--llm-dir"
        container = "/host/comfy-models" if kind == "media" else "/host/llm-models"
        try:
            result = subprocess.run(
                [binary, "mount-dirs", "--no-open", flag, path],
                capture_output=True,
                text=True,
                timeout=420,
                check=False,
            )
            if result.returncode != 0:
                lines = [line for line in (result.stdout + result.stderr).splitlines() if line.strip()]
                raise RuntimeError(lines[-1] if lines else "Could not mount the directory")
        except Exception as exc:  # noqa: BLE001 - report launcher errors to the page
            GLib.idle_add(self.respond_js, token, {"error": str(exc)})
            return
        GLib.idle_add(self.respond_js, token, {"containerPath": container})

    def run_cli(self, command: str) -> None:
        binary = launcher_binary()
        if not binary:
            GLib.idle_add(self.finish_cli, False, "littleboy-ai CLI not found", command)
            return

        args = [binary, command]
        if command in {"start", "restart", "update"}:
            args.append("--no-open")

        try:
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=420,
                check=False,
            )
            ok = result.returncode == 0
            if command == "check-update" and ok:
                lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                message = lines[0] if lines else ""
            else:
                lines = [line for line in (result.stdout + result.stderr).splitlines() if line.strip()]
                message = lines[-1] if lines else ""
        except Exception as exc:  # noqa: BLE001 - show any launcher failure in the UI
            ok = False
            message = str(exc)

        GLib.idle_add(self.finish_cli, ok, message, command)

    def finish_cli(self, ok: bool, message: str, command: str) -> bool:
        if command == "check-update":
            if ok and message == "update available":
                self.update_available = True
                if self.update_button is not None:
                    self.update_button.set_label("Update")
                self.set_status("Update available", busy=False)
            elif ok:
                self.update_available = False
                if self.update_button is not None:
                    self.update_button.set_label("Check for update")
                self.set_status("Up to date", busy=False)
            else:
                self.set_status("Update check failed", busy=False)
                self.show_error(message or "Update check failed")
            return False

        if ok:
            self.set_status("Backend ready", busy=False)
            if self.webview is not None:
                self.webview.load_uri(self.url)
        else:
            self.set_status("Backend failed — see details", busy=False)
            self.show_error(message or "Unknown launcher error")
        return False  # GLib idle callbacks must return False

    def show_error(self, message: str) -> None:
        if self.window is None:
            return
        dialog = Gtk.MessageDialog(
            transient_for=self.window,
            flags=0,
            message_type=Gtk.MessageType.ERROR,
            buttons=Gtk.ButtonsType.OK,
            text=message,
        )
        dialog.set_title(APP_NAME)
        dialog.run()
        dialog.destroy()

    def on_start(self, _button: Gtk.Button) -> None:
        self.set_status("Starting backend…", busy=True)
        threading.Thread(target=self.run_cli, args=("restart",), daemon=True).start()

    def on_stop(self, _button: Gtk.Button) -> None:
        self.set_status("Stopping backend…", busy=True)
        threading.Thread(target=self.run_cli, args=("stop",), daemon=True).start()

    def on_reload(self, _button: Gtk.Button) -> None:
        if self.webview is not None:
            self.webview.reload()

    def on_browser(self, _button: Gtk.Button) -> None:
        import webbrowser

        webbrowser.open(self.url)

    def on_update(self, _button: Gtk.Button) -> None:
        if self.update_available:
            self.update_available = False
            if self.update_button is not None:
                self.update_button.set_label("Check for update")
            self.set_status("Updating container image…", busy=True)
            threading.Thread(target=self.run_cli, args=("update",), daemon=True).start()
        else:
            self.set_status("Checking for update…", busy=True)
            threading.Thread(target=self.run_cli, args=("check-update",), daemon=True).start()


def main() -> int:
    url = os.environ.get("LITTLEBIT_URL", DEFAULT_URL)
    app = LittleBoyApp(url)
    return app.run(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
