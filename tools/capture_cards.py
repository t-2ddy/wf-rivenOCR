"""Saves riven cards opened from chat links, driven by the game's own log (like Lotus).

    python tools/capture_cards.py                 # saves to data/raw, goal 250
    python tools/capture_cards.py --goal 400 --quiet

Run it, play: click riven links in chat. Each card that opens is saved once it has finished
fading in, and the running count is printed (with a short beep). Ctrl+C stops it.

How it works (ported from Lotus's overlay):
- Warframe sends every log line through Windows' debug channel (OutputDebugString). This tool
  listens there, read-only. Only ONE program can listen: quit Lotus, AlecaFrame and DebugView
  first. (EE.log itself is written 10-20 s late, after the card has usually closed.)
- A chat-link riven logs `ThemedDetailedPurchaseDialog.lua: PopulateInfo->.../Randomized/<type>`
  while the item-details dialog is open (`... DBG: HudVis N`, N going up when it opens).
- Then the card area is watched: once lilac riven text is there and two frames in a row
  match, the card crop is saved. The mod screen and reroll screen never trigger it.

Saved per card: data/raw/<capture_id>/card.png + meta.json (+ text_signature.npy, used to spot
duplicates). Only the card is saved (no chat,
no player names). The same card at the same game resolution is saved once; the same card at a
different resolution is saved again on purpose (the dataset's second setting).
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import mss
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rivenocr.screen import (  # noqa: E402
    CARD_FULL, CARD_TEXT, grey_thumb, has_card, signature_distance, text_box_in_card, text_signature,
)

GAME_EXE = "warframe.x64.exe"

# Timings (Lotus: INSPECT_OPENED, INSPECT_DELAY; the rest measured for the fade-in).
OPENED_WINDOW = 2.0  # a riven line counts if the dialog opened within this many seconds
FIRST_LOOK = 0.2  # wait this long after the line before looking
POLL_EVERY = 0.12  # then look this often
MIN_SETTLE = 0.5  # never save before this long after the line (card fades in ~0.5 s)
GIVE_UP = 4.0  # stop looking after this long
STILL = 1.5  # mean grey change between frames (0-255) that counts as "not changing"
# Text signatures this close (with the same riven type and resolution) are the same card. Same
# card measured 0.002-0.006 apart, different cards at least 0.021 (see rivenocr/screen.py).
SAME_CARD = 0.01

# ---------------------------------------------------------------------------------------------
# Windows API (ctypes)

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
u32 = ctypes.WinDLL("user32", use_last_error=True)

ERROR_ALREADY_EXISTS = 183
PAGE_READWRITE = 0x04
FILE_MAP_READ = 0x04
WAIT_OBJECT_0 = 0
INVALID_HANDLE_VALUE = wt.HANDLE(-1).value
TH32CS_SNAPPROCESS = 0x2

k32.CreateEventW.restype = wt.HANDLE
k32.CreateEventW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
k32.CreateFileMappingW.restype = wt.HANDLE
k32.CreateFileMappingW.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.DWORD, wt.LPCWSTR]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.MapViewOfFile.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_size_t]
k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
k32.SetEvent.argtypes = [wt.HANDLE]
k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
k32.WaitForSingleObject.restype = wt.DWORD
k32.CloseHandle.argtypes = [wt.HANDLE]
k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


k32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
k32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]

WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
u32.EnumWindows.argtypes = [WNDENUMPROC, wt.LPARAM]
u32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
u32.IsWindowVisible.argtypes = [wt.HWND]
u32.IsIconic.argtypes = [wt.HWND]
u32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
u32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
u32.GetForegroundWindow.restype = wt.HWND
u32.MessageBeep.argtypes = [wt.UINT]


def make_dpi_aware() -> None:
    """Window positions in real pixels (otherwise Windows scales them on high-DPI screens)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        u32.SetProcessDPIAware()


def find_pid(exe: str) -> int | None:
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return None
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() == exe:
                return entry.th32ProcessID
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return None


@dataclass
class GameWindow:
    hwnd: int
    x: int
    y: int
    width: int
    height: int


def find_game_window(pid: int) -> GameWindow | None:
    """The game's largest visible window, as its client area in screen pixels."""
    best: list = []

    @WNDENUMPROC
    def each(hwnd, _):
        owner = wt.DWORD()
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and u32.IsWindowVisible(hwnd) and not u32.IsIconic(hwnd):
            r = wt.RECT()
            if u32.GetClientRect(hwnd, ctypes.byref(r)):
                area = (r.right - r.left) * (r.bottom - r.top)
                if not best or area > best[1]:
                    best[:] = [hwnd, area]
        return True

    u32.EnumWindows(each, 0)
    if not best:
        return None
    hwnd = best[0]
    r, origin = wt.RECT(), wt.POINT()
    u32.GetClientRect(hwnd, ctypes.byref(r))
    u32.ClientToScreen(hwnd, ctypes.byref(origin))
    w, h = r.right - r.left, r.bottom - r.top
    return GameWindow(hwnd, origin.x, origin.y, w, h) if w > 200 and h > 200 else None


# ---------------------------------------------------------------------------------------------
# Live game log (Windows debug channel, the one DebugView uses)


class LogFeed(threading.Thread):
    """Puts each of the game's log lines on `lines`. `state` is 'listening', 'busy' or an error."""

    BUFFER = 4096

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.lines: queue.Queue[str] = queue.Queue()
        self.state = "starting"
        self.game_pid: int | None = None  # set by the main thread

    def run(self) -> None:
        while True:
            try:
                self.listen()
            except OSError as e:
                self.state = f"error: {e}"
            time.sleep(5)

    def listen(self) -> None:
        buffer_ready = k32.CreateEventW(None, False, False, "DBWIN_BUFFER_READY")
        if not buffer_ready:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            k32.CloseHandle(buffer_ready)
            self.state = "busy"
            return
        data_ready = k32.CreateEventW(None, False, False, "DBWIN_DATA_READY")
        mapping = k32.CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, 0, self.BUFFER, "DBWIN_BUFFER")
        view = k32.MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, self.BUFFER) if mapping else None
        if not data_ready or not view:
            for h in (buffer_ready, data_ready, mapping):
                if h:
                    k32.CloseHandle(h)
            raise OSError("couldn't open the debug channel")
        self.state = "listening"
        try:
            while True:
                # The game waits on BUFFER_READY before each line, so this loop must never block
                # on anything slow: lines go on a queue and the main thread does the rest.
                k32.SetEvent(buffer_ready)
                if k32.WaitForSingleObject(data_ready, 1000) != WAIT_OBJECT_0:
                    continue
                raw = ctypes.string_at(view, self.BUFFER)
                pid = int.from_bytes(raw[:4], "little")
                if pid != self.game_pid:
                    continue
                text = raw[4:].split(b"\0", 1)[0].decode("utf-8", "replace")
                for line in text.split("\n"):
                    if line.strip():
                        self.lines.put(line.rstrip("\r"))
        finally:
            k32.UnmapViewOfFile(view)
            for h in (buffer_ready, data_ready, mapping):
                k32.CloseHandle(h)


# ---------------------------------------------------------------------------------------------
# Log lines that matter (Lotus: src-tauri/src/overlay/events.rs)

RIVEN_RE = re.compile(r"ThemedDetailedPurchaseDialog\.lua: PopulateInfo->(\S*/Randomized/(\w+))")
HUDVIS_RE = re.compile(r"ThemedDetailedPurchaseDialog\.lua: DBG: HudVis (\d+)")
WEAPON_RE = re.compile(r"ResourceLoader .*\((/Lotus/Weapons/[^)]+)\).*Found")


def parse(line: str) -> tuple[str, str | int] | None:
    if m := RIVEN_RE.search(line):
        return "riven", m.group(2)
    if m := HUDVIS_RE.search(line):
        return "hudvis", int(m.group(1))
    if m := WEAPON_RE.search(line):
        return "weapon", m.group(1)
    return None


# ---------------------------------------------------------------------------------------------
# Capturing


@dataclass
class Look:
    """Watching the card area after a riven line, until the card has settled."""

    riven_type: str
    weapon: str | None
    started: float
    next_at: float
    frames: int = 0
    last_thumb: np.ndarray | None = None


@dataclass
class Saved:
    riven_type: str
    size: tuple[int, int]
    signature: np.ndarray


@dataclass
class Counts:
    total: int = 0
    session: int = 0
    duplicates: int = 0
    missed: int = 0
    known: list[Saved] = field(default_factory=list)


def load_saved(out: Path) -> Counts:
    counts = Counts()
    for meta in out.glob("*/meta.json"):
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            sig = np.load(meta.parent / "text_signature.npy")
        except (KeyError, ValueError, OSError):
            continue
        counts.known.append(Saved(m["riven_type"], tuple(m["game_size"]), sig))
        counts.total += 1
    return counts


def grab(sct: mss.base.MSSBase, rect: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = rect
    shot = sct.grab({"left": x, "top": y, "width": w, "height": h})
    return np.asarray(shot)[..., [2, 1, 0]]  # BGRA -> RGB


def beep(quiet: bool) -> None:
    if not quiet:
        u32.MessageBeep(0)  # MB_OK, asynchronous


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "data" / "raw"), help="folder for captures")
    p.add_argument("--goal", type=int, default=250, help="cards to collect (shown in the count)")
    p.add_argument("--quiet", action="store_true", help="no beep on save")
    p.add_argument("--keep-duplicates", action="store_true", help="save the same card again at the same resolution")
    p.add_argument("--verbose", action="store_true", help="print every riven line and decision")
    args = p.parse_args()

    make_dpi_aware()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = load_saved(out)
    print(f"Saving to {out}  ({counts.total} already there, goal {args.goal})")
    print("Open riven links in chat. Ctrl+C to stop.\n")

    feed = LogFeed()
    feed.start()
    sct = mss.mss()

    level = 0  # item-details dialog depth (HudVis)
    opened_at = 0.0
    pending: tuple[float, str] | None = None  # riven line seen before the dialog opened
    weapon: tuple[float, str] | None = None
    look: Look | None = None
    game: GameWindow | None = None
    last_status = ""
    checked_game = 0.0

    def status(text: str) -> None:
        nonlocal last_status
        if text != last_status:
            print(text)
            last_status = text

    def start(riven_type: str, now: float) -> None:
        nonlocal look
        w = weapon[1] if weapon and now - weapon[0] < 3 else None
        look = Look(riven_type, w, now, now + FIRST_LOOK)
        if args.verbose:
            print(f"  riven opened: {riven_type} ({w or 'weapon unknown'})")

    def save(look: Look, img: np.ndarray, text: np.ndarray, game: GameWindow, rect: tuple[int, int, int, int]) -> None:
        size = (game.width, game.height)
        # Compare the text block only: rivens for one weapon share the card art.
        sig = text_signature(text)
        same = [s for s in counts.known
                if s.riven_type == look.riven_type and s.size == size and signature_distance(s.signature, sig) < SAME_CARD]
        if same and not args.keep_duplicates:
            counts.duplicates += 1
            print(f"  already saved at {size[0]}x{size[1]} (skipped; {counts.duplicates} duplicates)")
            return
        capture_id = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
        folder = out / capture_id
        folder.mkdir(parents=True)
        Image.fromarray(img).save(folder / "card.png")
        np.save(folder / "text_signature.npy", sig)
        meta = {
            "capture_id": capture_id,
            "source": "chat-link",
            "riven_type": look.riven_type,
            "weapon": look.weapon,
            "game_size": list(size),
            "card_rect": list(rect),
            "text_box": list(text_box_in_card(*size)),
            "settle_ms": round((time.monotonic() - look.started) * 1000),
            "frames": look.frames,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        counts.known.append(Saved(look.riven_type, size, sig))
        counts.total += 1
        counts.session += 1
        beep(args.quiet)
        left = max(args.goal - counts.total, 0)
        print(f"  saved #{counts.total}  ({counts.session} this session, {left} to goal)  "
              f"{look.riven_type} {size[0]}x{size[1]}")

    try:
        while True:
            now = time.monotonic()
            if now - checked_game > 2:
                checked_game = now
                feed.game_pid = find_pid(GAME_EXE)
                game = find_game_window(feed.game_pid) if feed.game_pid else None
                if feed.state == "busy":
                    status("Another program is reading the game log (Lotus, AlecaFrame or DebugView?). Quit it; retrying...")
                elif feed.state.startswith("error"):
                    status(f"Log feed {feed.state}; retrying...")
                elif not feed.game_pid:
                    status("Waiting for Warframe to start...")
                elif not game:
                    status("Waiting for the Warframe window...")
                elif feed.state == "listening":
                    status(f"Listening. Game window {game.width}x{game.height}.")

            # Log lines: everything waiting (the game can log dozens a second).
            lines = []
            try:
                lines.append(feed.lines.get(timeout=0.03))
                while len(lines) < 1000:
                    lines.append(feed.lines.get_nowait())
            except queue.Empty:
                pass
            for line in lines:
                if not (event := parse(line)):
                    continue
                kind, value = event
                if kind == "weapon":
                    weapon = (now, value)
                elif kind == "hudvis":
                    if value < level:  # a dialog closed
                        if look:
                            counts.missed += 1
                            print(f"  card closed before it settled ({counts.missed} missed)")
                        look, pending = None, None
                    else:
                        opened_at = now
                        if pending and now - pending[0] < OPENED_WINDOW:
                            start(pending[1], now)
                            pending = None
                    level = value
                elif kind == "riven":
                    if level > 0 or now - opened_at < OPENED_WINDOW:
                        start(value, now)
                    else:
                        pending = (now, value)

            # Watching the card.
            if look and game and now >= look.next_at:
                look.next_at = now + POLL_EVERY
                if now - look.started > GIVE_UP:
                    counts.missed += 1
                    print(f"  no settled card after {GIVE_UP:.0f} s ({counts.missed} missed)")
                    look = None
                    continue
                if u32.GetForegroundWindow() != game.hwnd:
                    continue  # something else is on top of the game
                full_rect = CARD_FULL.on(game.x, game.y, game.width, game.height)
                text_rect = CARD_TEXT.on(game.x, game.y, game.width, game.height)
                img = grab(sct, full_rect)
                tx, ty = text_rect[0] - full_rect[0], text_rect[1] - full_rect[1]
                text = img[ty:ty + text_rect[3], tx:tx + text_rect[2]]
                look.frames += 1
                if not has_card(text):
                    look.last_thumb = None
                    continue
                thumb = grey_thumb(text)
                still = look.last_thumb is not None and float(np.abs(thumb - look.last_thumb).mean()) < STILL
                look.last_thumb = thumb
                if still and now - look.started >= MIN_SETTLE:
                    save(look, img, text, game, full_rect)
                    look = None
    except KeyboardInterrupt:
        print(f"\nStopped. {counts.session} saved this session, {counts.total} in total "
              f"(goal {args.goal}); {counts.duplicates} duplicates skipped, {counts.missed} missed.")


if __name__ == "__main__":
    main()
