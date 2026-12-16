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
import time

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


SNI_XML = """
<node>
  <interface name="org.kde.StatusNotifierItem">
    <method name="Activate">
      <arg type="i" name="x" direction="in"/>
      <arg type="i" name="y" direction="in"/>
    </method>
    <method name="SecondaryActivate">
      <arg type="i" name="x" direction="in"/>
      <arg type="i" name="y" direction="in"/>
    </method>
    <method name="ContextMenu">
      <arg type="i" name="x" direction="in"/>
      <arg type="i" name="y" direction="in"/>
    </method>
    <method name="Scroll">
      <arg type="i" name="delta" direction="in"/>
      <arg type="s" name="orientation" direction="in"/>
    </method>
    <property name="Id" type="s" access="read"/>
    <property name="Category" type="s" access="read"/>
    <property name="Status" type="s" access="read"/>
    <property name="Title" type="s" access="read"/>
    <property name="IconName" type="s" access="read"/>
    <property name="IconPixmap" type="a(iiay)" access="read"/>
    <property name="OverlayIconName" type="s" access="read"/>
    <property name="OverlayIconPixmap" type="a(iiay)" access="read"/>
    <property name="AttentionIconName" type="s" access="read"/>
    <property name="AttentionIconPixmap" type="a(iiay)" access="read"/>
    <property name="AttentionMovieName" type="s" access="read"/>
    <property name="ToolTip" type="(s(iiay)ss)" access="read"/>
    <property name="Menu" type="o" access="read"/>
    <property name="IsMenu" type="b" access="read"/>
    <signal name="NewStatus"><arg type="s" name="status"/></signal>
    <signal name="NewIcon"/>
    <signal name="NewTitle"><arg type="s" name="title"/></signal>
    <signal name="NewToolTip"/>
  </interface>
</node>
"""

# GNOME's AppIndicator extension and KDE both speak the Canonical DBusMenu
# interface. The older org.freedesktop.dbusmenu interface (with its Get method)
# is not read by either, which previously left the tray icon without a menu.
MENU_XML = """
<node>
  <interface name="com.canonical.dbusmenu">
    <property name="Version" type="u" access="read"/>
    <property name="TextDirection" type="s" access="read"/>
    <property name="Status" type="s" access="read"/>
    <property name="IconThemePath" type="as" access="read"/>
    <method name="GetLayout">
      <arg type="i" name="parent_id" direction="in"/>
      <arg type="i" name="recursion_depth" direction="in"/>
      <arg type="as" name="property_names" direction="in"/>
      <arg type="u" name="revision" direction="out"/>
      <arg type="(ia{sv}av)" name="layout" direction="out"/>
    </method>
    <method name="GetGroupProperties">
      <arg type="ai" name="ids" direction="in"/>
      <arg type="as" name="property_names" direction="in"/>
      <arg type="a(ia{sv})" name="properties" direction="out"/>
    </method>
    <method name="GetProperty">
      <arg type="i" name="id" direction="in"/>
      <arg type="s" name="name" direction="in"/>
      <arg type="v" name="value" direction="out"/>
    </method>
    <method name="Event">
      <arg type="i" name="id" direction="in"/>
      <arg type="s" name="event_id" direction="in"/>
      <arg type="v" name="data" direction="in"/>
      <arg type="u" name="timestamp" direction="in"/>
    </method>
    <method name="EventGroup">
      <arg type="a(isvu)" name="events" direction="in"/>
      <arg type="ai" name="id_errors" direction="out"/>
    </method>
    <method name="AboutToShow">
      <arg type="i" name="id" direction="in"/>
      <arg type="b" name="update_needed" direction="out"/>
    </method>
    <method name="AboutToShowGroup">
      <arg type="ai" name="ids" direction="in"/>
      <arg type="ai" name="updates_needed" direction="out"/>
      <arg type="ai" name="id_errors" direction="out"/>
    </method>
    <method name="AboutToClose">
      <arg type="i" name="id" direction="in"/>
    </method>
    <signal name="LayoutUpdated">
      <arg type="u" name="revision"/>
      <arg type="i" name="parent"/>
    </signal>
  </interface>
</node>
"""


class TrayMenu:
    """Canonical DBusMenu (com.canonical.dbusmenu) server for the tray menu."""

    ITEMS = {
        1: ("Show / Hide LittleBoy AI", "show"),
        2: ("Check for update", "update"),
        3: ("Quit LittleBoy AI", "quit"),
    }

    def __init__(self, connection: Gio.DBusConnection, path: str, callbacks: dict) -> None:
        self.connection = connection
        self.callbacks = callbacks
        self.revision = 1
        info = Gio.DBusNodeInfo.new_for_xml(MENU_XML).interfaces[0]
        self.registration = connection.register_object(
            path, info, self.on_method, self.get_property, None
        )

    def properties(self, item_id: int) -> dict[str, GLib.Variant]:
        if item_id == 0:
            return {
                "type": GLib.Variant("s", "menu"),
                "children-display": GLib.Variant("s", "submenu"),
            }
        label, _action = self.ITEMS.get(item_id, ("", ""))
        return {
            "type": GLib.Variant("s", "menuitem"),
            "label": GLib.Variant("s", label),
            "enabled": GLib.Variant("b", True),
            "visible": GLib.Variant("b", True),
        }

    @staticmethod
    def filtered(props: dict[str, GLib.Variant], names: list[str]) -> dict[str, GLib.Variant]:
        if not names:
            return dict(props)
        return {key: value for key, value in props.items() if key in names}

    def layout(self, item_id: int, depth: int) -> tuple:
        children: list[GLib.Variant] = []
        if item_id == 0 and depth != 0:
            children = [
                GLib.Variant("(ia{sv}av)", self.layout(child_id, depth - 1))
                for child_id in self.ITEMS
            ]
        return (item_id, self.properties(item_id), children)

    def trigger(self, item_id: int) -> None:
        action = self.ITEMS.get(item_id, ("", ""))[1]
        callback = self.callbacks.get(action)
        if callable(callback):
            GLib.idle_add(callback)

    def on_method(
        self,
        _connection: Gio.DBusConnection,
        _sender: str,
        _path: str,
        _interface: str,
        method: str,
        params: GLib.Variant,
        invocation: Gio.DBusMethodInvocation,
    ) -> bool:
        if method == "GetLayout":
            item_id, depth, names = params.unpack()
            item_id, props, children = self.layout(item_id, depth)
            layout = (item_id, self.filtered(props, names), children)
            invocation.return_value(
                GLib.Variant("(u(ia{sv}av))", (self.revision, layout))
            )
        elif method == "GetGroupProperties":
            ids, names = params.unpack()
            result = [
                (item_id, self.filtered(self.properties(item_id), names))
                for item_id in ids
            ]
            invocation.return_value(GLib.Variant("(a(ia{sv}))", (result,)))
        elif method == "GetProperty":
            item_id, name = params.unpack()
            value = self.properties(item_id).get(name, GLib.Variant("s", ""))
            invocation.return_value(GLib.Variant("(v)", (value,)))
        elif method == "Event":
            item_id, event_id, _data, _timestamp = params.unpack()
            if event_id in {"clicked", "activate"}:
                self.trigger(item_id)
        elif method == "EventGroup":
            (events,) = params.unpack()
            for item_id, event_id, _data, _timestamp in events:
                if event_id in {"clicked", "activate"}:
                    self.trigger(item_id)
            invocation.return_value(GLib.Variant("(ai)", ([],)))
        elif method == "AboutToShow":
            invocation.return_value(GLib.Variant("(b)", (True,)))
        elif method == "AboutToShowGroup":
            invocation.return_value(GLib.Variant("(aiai)", ([], [])))
        elif method == "AboutToClose":
            pass
        else:
            return False
        return True

    def get_property(
        self,
        _connection: Gio.DBusConnection,
        _sender: str,
        _path: str,
        _interface: str,
        name: str,
    ) -> GLib.Variant | None:
        properties = {
            "Version": GLib.Variant("u", 3),
            "TextDirection": GLib.Variant("s", "ltr"),
            "Status": GLib.Variant("s", "normal"),
            "IconThemePath": GLib.Variant("as", []),
        }
        return properties.get(name)


class StatusNotifierTray:
    """Standards-based StatusNotifierItem so the app works under Wayland/GNOME."""

    def __init__(self, icon: str, callbacks: dict) -> None:
        self.callbacks = callbacks
        self.connection = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.object_path = "/StatusNotifierItem"
        self.menu_path = "/StatusNotifierItem/menu"
        self.bus_name = f"org.kde.StatusNotifierItem-{os.getpid()}-{int(time.time())}"
        self.icon_pixmap = self.load_pixmap(icon)
        self.menu_registration = 0
        self.registration = 0
        self.owned = False
        self.registered = False

        self.menu = TrayMenu(
            self.connection,
            self.menu_path,
            {
                "show": self.activate,
                "update": self.check_update,
                "quit": self.quit,
            },
        )
        self.menu_registration = self.menu.registration
        self.own_name()
        info = Gio.DBusNodeInfo.new_for_xml(SNI_XML).interfaces[0]
        self.registration = self.connection.register_object(
            self.object_path, info, self.on_method, self.get_property, None
        )
        self.registered = self.register_with_watcher()

    @staticmethod
    def load_pixmap(icon: str) -> list[tuple[int, int, bytes]]:
        if not icon or not os.path.isfile(icon):
            return []
        try:
            pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_size(icon, 64, 64)
        except Exception:
            return []
        width = pixbuf.get_width()
        height = pixbuf.get_height()
        channels = pixbuf.get_n_channels()
        rowstride = pixbuf.get_rowstride()
        pixels = pixbuf.get_pixels()
        argb = bytearray()
        for y in range(height):
            row = pixels[y * rowstride : (y + 1) * rowstride]
            for x in range(width):
                pixel = row[x * channels : (x + 1) * channels]
                red, green, blue = pixel[0], pixel[1], pixel[2]
                alpha = pixel[3] if channels == 4 else 255
                argb.extend((alpha, red, green, blue))
        return [(width, height, bytes(argb))]

    def own_name(self) -> None:
        try:
            reply = self.connection.call_sync(
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "RequestName",
                GLib.Variant("(su)", (self.bus_name, 0)),
                None,
                Gio.DBusCallFlags.NONE,
                3000,
                None,
            ).unpack()[0]
            self.owned = reply in {1, 3}
        except GLib.Error:
            self.owned = False

    def register_with_watcher(self) -> bool:
        # KDE/StatusNotifierItem and several GNOME extensions expect the object
        # path; older watchers expect the service name. Accept either.
        for argument in (self.bus_name, self.object_path):
            try:
                for watcher_path in ("/StatusNotifierWatcher", "/org/kde/StatusNotifierWatcher"):
                    try:
                        self.connection.call_sync(
                            "org.kde.StatusNotifierWatcher",
                            watcher_path,
                            "org.kde.StatusNotifierWatcher",
                            "RegisterStatusNotifierItem",
                            GLib.Variant("(s)", (argument,)),
                            None,
                            Gio.DBusCallFlags.NONE,
                            3000,
                            None,
                        )
                        return True
                    except GLib.Error:
                        continue
            except GLib.Error:
                continue
        return False

    def activate(self) -> None:
        GLib.idle_add(self.callbacks["show"])

    def check_update(self) -> None:
        GLib.idle_add(self.callbacks["update"])

    def quit(self) -> None:
        GLib.idle_add(self.callbacks["quit"])

    def on_method(
        self,
        _connection: Gio.DBusConnection,
        _sender: str,
        _path: str,
        _interface: str,
        method: str,
        _params: GLib.Variant,
        _invocation: Gio.DBusMethodInvocation,
    ) -> bool:
        if method in {"Activate", "SecondaryActivate"}:
            self.activate()
            return True
        if method in {"ContextMenu", "Scroll"}:
            # The menu is exported separately; the watcher renders it.
            return True
        return False

    def get_property(
        self,
        _connection: Gio.DBusConnection,
        _sender: str,
        _path: str,
        _interface: str,
        name: str,
    ) -> GLib.Variant | None:
        empty_pixmap: tuple[int, int, bytes] = (0, 0, b"")
        tooltip_icon = self.icon_pixmap[0] if self.icon_pixmap else empty_pixmap
        properties = {
            "Id": GLib.Variant("s", "littleboy-ai"),
            "Category": GLib.Variant("s", "ApplicationStatus"),
            "Status": GLib.Variant("s", "Active"),
            "Title": GLib.Variant("s", APP_NAME),
            "IconName": GLib.Variant("s", "littleboy-ai"),
            "IconPixmap": GLib.Variant("a(iiay)", self.icon_pixmap),
            "OverlayIconName": GLib.Variant("s", ""),
            "OverlayIconPixmap": GLib.Variant("a(iiay)", []),
            "AttentionIconName": GLib.Variant("s", ""),
            "AttentionIconPixmap": GLib.Variant("a(iiay)", []),
            "AttentionMovieName": GLib.Variant("s", ""),
            "ToolTip": GLib.Variant(
                "(s(iiay)ss)",
                ("littleboy-ai", tooltip_icon, APP_NAME, "Local AI backend running in background"),
            ),
            "Menu": GLib.Variant("o", self.menu_path),
            "IsMenu": GLib.Variant("b", False),
        }
        return properties.get(name)

    def close(self) -> None:
        for registration in (self.registration, self.menu_registration):
            if registration:
                try:
                    self.connection.unregister_object(registration)
                except GLib.Error:
                    pass
        if self.owned:
            try:
                self.connection.call_sync(
                    "org.freedesktop.DBus",
                    "/org/freedesktop/DBus",
                    "org.freedesktop.DBus",
                    "ReleaseName",
                    GLib.Variant("(s)", (self.bus_name,)),
                    None,
                    Gio.DBusCallFlags.NONE,
                    1000,
                    None,
                )
            except GLib.Error:
                pass
        self.owned = False


class LittleBoyApp(Gtk.Application):
    def __init__(self, url: str) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.FLAGS_NONE)
        self.url = url
        self.window: Gtk.ApplicationWindow | None = None
        self.webview: WebKit2.WebView | None = None
        self.update_button: Gtk.Button | None = None
        self.tray: object | None = None
        self.held = False
        self.quitting = False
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
        window.connect("destroy", self.on_window_destroy)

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
            "font:16px/1.5 system-ui,sans-serif;display:grid;place-items:center}"
            ".wrap{text-align:center;max-width:34rem;padding:24px}"
            ".dot{display:inline-block;width:10px;height:10px;border-radius:50%;"
            "background:#f0a020;margin-right:10px;vertical-align:middle;"
            "animation:pulse 1.2s infinite}@keyframes pulse{50%{opacity:.35}}"
            ".title{font-size:18px;margin-bottom:10px}"
            "#status{color:#a9b4c0;font-size:13px;min-height:1.5em;word-break:break-word}"
            "#elapsed{color:#7f8a96;font-size:12px;margin-top:10px}"
            "#verbose{margin-top:14px;text-align:left;font:10px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;"
            "color:#7f8a96;opacity:.72;max-height:7.5em;overflow:hidden;"
            "-webkit-mask-image:linear-gradient(to bottom,transparent,black 18%,black 82%,transparent);"
            "mask-image:linear-gradient(to bottom,transparent,black 18%,black 82%,transparent)}"
            "#verbose div{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}</style>"
            "<div class='wrap'>"
            "<div class='title'><span class='dot'></span>Starting LittleBoy AI</div>"
            "<div id='status'>Starting backend…</div>"
            "<div id='elapsed'></div>"
            "<div id='verbose' aria-hidden='true'></div>"
            "</div>"
            "<script>"
            "const started=Date.now();"
            "window.__lbPush=(msg)=>{const v=document.getElementById('verbose');"
            "if(!v||!msg)return;const d=document.createElement('div');d.textContent=msg;"
            "v.appendChild(d);while(v.children.length>5)v.removeChild(v.firstChild);};"
            "window.__lbPush('Starting backend…');"
            "setInterval(()=>{const s=Math.floor((Date.now()-started)/1000);"
            "const m=Math.floor(s/60);"
            "document.getElementById('elapsed').textContent="
            "m?`${m}m ${s%60}s`:`${s}s`;},250);"
            "</script>",
            self.url,
        )

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.pack_start(self.webview, True, True, 0)
        window.add(box)
        window.show_all()

        self.tray = self.build_tray(icon)
        if self.tray is not None:
            self.hold()  # keep the app alive when the window is hidden to tray
            self.held = True

        threading.Thread(target=self.run_cli, args=("start",), daemon=True).start()

    def set_busy(self, busy: bool) -> None:
        if self.update_button is not None:
            self.update_button.set_sensitive(not busy)

    def build_tray(self, icon: str) -> object | None:
        """Create a tray icon; return None when the desktop has no status area."""
        try:
            tray = StatusNotifierTray(
                icon,
                {
                    "show": self.on_tray_activate,
                    "update": lambda: self.on_update(None),
                    "quit": self.quit_from_tray,
                },
            )
            if tray.registered:
                return tray
            tray.close()
        except Exception:  # noqa: BLE001 - fall back to the legacy tray below
            pass

        try:
            if icon and os.path.isfile(icon):
                legacy = Gtk.StatusIcon.new_from_file(icon)
            else:
                legacy = Gtk.StatusIcon.new_from_icon_name("littleboy-ai")
            legacy.set_tooltip_text(APP_NAME)
            legacy.connect("activate", self.on_tray_activate)
            legacy.connect("popup-menu", self.on_tray_popup)
            return legacy
        except Exception:  # noqa: BLE001 - tray is optional
            return None

    def on_window_delete(self, _window: Gtk.Window, _event: object) -> bool:
        """Minimize to the tray instead of quitting when a tray is available."""
        if self.tray is None or self.window is None:
            return False
        self.window.hide()
        return True

    def on_window_destroy(self, _window: Gtk.Window) -> None:
        self.window = None
        if self.tray is None or self.quitting:
            self.quit()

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

    def close_tray(self) -> None:
        if self.tray is None:
            return
        close = getattr(self.tray, "close", None)
        if callable(close):
            close()
        elif hasattr(self.tray, "set_visible"):
            self.tray.set_visible(False)
        self.tray = None

    def quit_from_tray(self) -> None:
        if self.quitting:
            return
        self.quitting = True
        self.close_tray()
        if self.window is not None:
            self.window.destroy()
            self.window = None
        threading.Thread(target=self._shutdown_backend_and_quit, daemon=True).start()

    def _shutdown_backend_and_quit(self) -> None:
        binary = launcher_binary()
        if binary:
            try:
                subprocess.run(
                    [binary, "stop"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            except Exception:
                pass
        GLib.idle_add(self._final_quit)

    def _final_quit(self) -> bool:
        if self.held:
            self.release()
            self.held = False
        self.quit()
        return False

    def do_shutdown(self) -> None:
        self.close_tray()
        if self.held:
            self.release()
            self.held = False
        Gtk.Application.do_shutdown(self)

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

    def update_splash(self, message: str, verbose: bool = False) -> bool:
        if self.webview is None or not message:
            return False
        payload = json.dumps(message)
        push = "true" if verbose else "false"
        self.webview.run_javascript(
            "(() => {"
            f" const msg = {payload};"
            f" const push = {push};"
            " const el = document.getElementById('status');"
            " if (el) el.textContent = msg;"
            " if (push && window.__lbPush) window.__lbPush(msg);"
            " })();"
        )
        return False

    def run_cli(self, command: str) -> None:
        binary = launcher_binary()
        if not binary:
            GLib.idle_add(self.finish_cli, False, "littleboy-ai CLI not found", command)
            return

        args = [binary, command]
        if command in {"start", "restart", "update"}:
            args.append("--no-open")

        try:
            proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            lines: list[str] = []
            last_line = {"text": "Starting backend…", "at": time.monotonic()}
            stop = threading.Event()

            def heartbeat() -> None:
                while not stop.wait(2):
                    age = int(time.monotonic() - last_line["at"])
                    msg = last_line["text"]
                    if age >= 2:
                        GLib.idle_add(self.update_splash, f"{msg} ({age}s)", False)

            hb = threading.Thread(target=heartbeat, daemon=True)
            if command == "start":
                hb.start()
            assert proc.stdout is not None
            for raw in proc.stdout:
                for line in raw.replace("\r", "\n").split("\n"):
                    text = line.strip()
                    if not text:
                        continue
                    lines.append(text)
                    clean = text.replace("LittleBoy AI: ", "")
                    last_line["text"] = clean
                    last_line["at"] = time.monotonic()
                    if command == "start":
                        GLib.idle_add(self.update_splash, clean, True)
            stop.set()
            ok = proc.wait(timeout=420) == 0
            if command == "check-update" and ok:
                message = lines[0] if lines else ""
            else:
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
