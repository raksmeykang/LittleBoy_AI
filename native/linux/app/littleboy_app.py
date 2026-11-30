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

# Title bars, task switchers and process listings should show the app name,
# not the Python script filename used to launch the window.
GLib.set_application_name(APP_NAME)
GLib.set_prgname("littleboy-ai")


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
        self.update_button: Gtk.Button | None = None
        self.tray: Gtk.StatusIcon | None = None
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
                pixbuf = GdkPixbuf.Pixbuf.new_from_file(icon)
                Gtk.Window.set_default_icon(pixbuf)
                window.set_icon(pixbuf)
            except Exception:
                pass
        # Match the desktop entry so docks/task switchers use the app icon.
        window.set_wmclass("littleboy-ai", APP_NAME)
        window.connect("delete-event", self.on_window_delete)

        header = Gtk.HeaderBar()
        header.set_show_close_button(True)
        header.set_title(APP_NAME)

        update_button = Gtk.Button(label="Check for update")
        update_button.set_tooltip_text("Check whether the container image needs rebuilding")
        update_button.connect("clicked", self.on_update)
        self.update_button = update_button
        header.pack_end(update_button)

        window.set_titlebar(header)

        content = WebKit2.UserContentManager()
        content.register_script_message_handler("littleboy")
        content.connect("script-message-received", self.on_script_message)
        self.webview = WebKit2.WebView.new_with_user_content_manager(content)
        settings = self.webview.get_settings()
        settings.set_property("enable-javascript", True)
        settings.set_property("enable-webgl", True)
        # Start with a local splash: the backend container may still be
        # starting, and loading the PWA too early produces a WebKit error page
        # that stays visible until the CLI-triggered reload.
        self.webview.load_html(
            "<!doctype html><meta charset='utf-8'>"
            "<style>html,body{height:100%;margin:0;background:#14171c;color:#e8ecf1;"
            "font:16px system-ui,sans-serif;display:grid;place-items:center}"
            "div{text-align:center}.dot{display:inline-block;width:10px;height:10px;"
            "border-radius:50%;background:#f0a020;margin-right:10px;"
            "animation:pulse 1.2s infinite}@keyframes pulse{50%{opacity:.35}}</style>"
            "<div><span class='dot'></span>Starting LittleBoy AI backend…</div>",
            self.url,
        )

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.pack_start(self.webview, True, True, 0)
        window.add(box)
        window.show_all()

        self.tray = self.build_tray(icon)
        if self.tray is not None:
            self.hold()  # keep the app alive when the window is hidden to tray

        threading.Thread(target=self.run_cli, args=("start",), daemon=True).start()

    def set_busy(self, busy: bool) -> None:
        if self.update_button is not None:
            self.update_button.set_sensitive(not busy)

    def build_tray(self, icon: str) -> Gtk.StatusIcon | None:
        """Create a tray icon; return None when the desktop has no status area."""
        try:
            if icon and os.path.isfile(icon):
                tray = Gtk.StatusIcon.new_from_file(icon)
            else:
                tray = Gtk.StatusIcon.new_from_icon_name("littleboy-ai")
            tray.set_tooltip_text(APP_NAME)
            tray.connect("activate", self.on_tray_activate)
            tray.connect("popup-menu", self.on_tray_popup)
            return tray
        except Exception:  # noqa: BLE001 - tray is optional
            return None

    def on_window_delete(self, _window: Gtk.Window, _event: object) -> bool:
        """Minimize to the tray instead of quitting when a tray is available."""
        if self.tray is None or self.window is None:
            return False
        self.window.hide()
        return True

    def on_tray_activate(self, *_args: object) -> None:
        if self.window is None:
            return
        if self.window.get_visible():
            self.window.hide()
        else:
            self.window.show_all()
            self.window.present()

    def on_tray_popup(self, _icon: Gtk.StatusIcon, button: int, activate_time: int) -> None:
        menu = Gtk.Menu()
        show = Gtk.MenuItem(label="Show / Hide LittleBoy AI")
        show.connect("activate", self.on_tray_activate)
        menu.append(show)
        update = Gtk.MenuItem(label="Check for update")
        update.connect("activate", self.on_update)
        menu.append(update)
        quit_item = Gtk.MenuItem(label="Quit LittleBoy AI")
        quit_item.connect("activate", lambda _item: self.quit_from_tray())
        menu.append(quit_item)
        menu.show_all()
        menu.popup(None, None, None, None, button, activate_time)

    def quit_from_tray(self) -> None:
        if self.tray is not None:
            self.tray.set_visible(False)
            self.tray = None
        if self.window is not None:
            self.window.destroy()
        self.release()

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
        self.set_busy(False)
        if command == "check-update":
            if ok and message == "update available":
                self.update_available = True
                if self.update_button is not None:
                    self.update_button.set_label("Update")
            elif ok:
                self.update_available = False
                if self.update_button is not None:
                    self.update_button.set_label("Check for update")
            else:
                self.show_error(message or "Update check failed")
            return False

        if ok:
            if self.webview is not None:
                self.webview.load_uri(self.url)
        else:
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

    def on_update(self, _button: Gtk.Button) -> None:
        if self.update_available:
            self.update_available = False
            if self.update_button is not None:
                self.update_button.set_label("Check for update")
            self.set_busy(True)
            threading.Thread(target=self.run_cli, args=("update",), daemon=True).start()
        else:
            self.set_busy(True)
            threading.Thread(target=self.run_cli, args=("check-update",), daemon=True).start()


def main() -> int:
    url = os.environ.get("LITTLEBIT_URL", DEFAULT_URL)
    app = LittleBoyApp(url)
    return app.run(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
