"""
Tea Minigame Automation Bot
===========================
Reads the order panel (top-right corner) via screenshot/color detection,
then clicks the matching ingredients on the table.

Requirements:
    pip install pyautogui pillow opencv-python numpy keyboard

Usage:
    python tea_bot.py

Hotkeys (global):
    F6  - Start / Stop automation loop
    F7  - Capture a new ingredient
    F8  - Quit

CLI flags:
    --set-region   Interactively set the order panel scan region
    --capture      Add a new ingredient via wizard
    --once         Run one detection cycle and exit
    --loop         Run continuously without hotkeys

Refill behaviour:
    If an ingredient has a "refill" location configured:
      - It will be refilled after every 2nd use within an order (configurable
        via 'refill_after_uses' in CONFIG).
      - It will also be refilled after the last ingredient in an order,
        restocking it ready for the next order.
"""

import time
import json
import os
import sys
import threading
from pathlib import Path

import pyautogui
import numpy as np
from PIL import Image, ImageGrab

# ── Hotkey backend ────────────────────────────────────────────────────────────

try:
    import keyboard as _kb
    KEYBOARD_LIB = True
except ImportError:
    KEYBOARD_LIB = False

try:
    from pynput import keyboard as _pynput
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False

if not KEYBOARD_LIB and not PYNPUT_AVAILABLE:
    print("[WARN] No hotkey library found. Install with:  pip install keyboard")

# ── OpenCV for template matching ─────────────────────────────────────
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("[WARN] opencv-python not installed – falling back to color-matching only.")

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = {
    # Region of the ORDER PANEL in screen pixels: (left, top, right, bottom)
    "order_panel_region": (1130, 45, 1420, 110),

    # Seconds to wait between individual clicks
    "click_delay": 0.25,

    # Seconds between full automation cycles
    "cycle_delay": 0.5,

    # OpenCV template matching threshold (0-1, higher = stricter)
    "match_threshold": 0.75,

    # Directory where ingredient icon PNGs are stored
    "template_dir": "templates",

    # Path to the ingredient -> location mapping file
    "ingredient_map_file": "ingredients.json",

    # How many times an ingredient is clicked before triggering a mid-order refill.
    # e.g. 2 = click, click, refill, click, click, refill ...
    "refill_after_uses": 100,

    # Seconds to wait after a refill click (can be much shorter than click_delay)
    "refill_delay": 0.1,

    # Screen coordinates [x, y] of the finished drink on the table.
    # After all ingredients are added the bot clicks here to serve the customer.
    # Set interactively with:  python tea_bot.py --set-serve
    "serve_location": None,

    # Ingredient names that skip the serve click (they are served differently).
    "no_serve_items": ["eggroll", "tiramisu", "strawberry_cheesecake"],

    # Print verbose debug info
    "debug": True,
}

# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT INGREDIENT MAP
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_INGREDIENTS: dict = {
}

# ─────────────────────────────────────────────────────────────────────────────
# CORE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class TeaBot:
    def __init__(self):
        self.cfg = CONFIG
        self.ingredients: dict = {}
        self.running = False

        # Per-ingredient use counter, reset each new order cycle.
        # Used to know when to trigger mid-order refills.
        self._use_counts: dict[str, int] = {}

        self._load_saved_config()
        self._load_ingredients()
        self._ensure_template_dir()

    # ── Setup ──────────────────────────────────────────────────────────────────

    def _ensure_template_dir(self):
        Path(self.cfg["template_dir"]).mkdir(exist_ok=True)

    def _load_ingredients(self):
        path = self.cfg["ingredient_map_file"]
        if os.path.exists(path):
            with open(path) as f:
                self.ingredients = json.load(f)
            print(f"[INFO] Loaded {len(self.ingredients)} ingredients from {path}")
        else:
            self.ingredients = DEFAULT_INGREDIENTS.copy()
            self._save_ingredients()
            print(f"[INFO] Created default {path} – update click coordinates!")

    def _save_ingredients(self):
        with open(self.cfg["ingredient_map_file"], "w") as f:
            json.dump(self.ingredients, f, indent=2)
        print(f"[INFO] Saved ingredients to {self.cfg['ingredient_map_file']}")

    def _load_saved_config(self):
        cfg_path = "bot_config.json"
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                overrides = json.load(f)
            for key, val in overrides.items():
                if key in self.cfg:
                    if isinstance(val, list) and isinstance(self.cfg[key], tuple):
                        self.cfg[key] = tuple(val)
                    else:
                        self.cfg[key] = val
            print(f"[INFO] Loaded config overrides from {cfg_path}")

    # ── Screenshot helpers ─────────────────────────────────────────────────────

    def grab_order_panel(self) -> Image.Image:
        region = self.cfg["order_panel_region"]
        if self.cfg["debug"]:
            print(f"  [SCAN] Using region: {region}")
        img = ImageGrab.grab(bbox=region)
        if self.cfg["debug"]:
            img.save("debug_order_panel.png")
        return img

    # ── Order detection ────────────────────────────────────────────────────────

    def detect_order_icons(self) -> list[str]:
        """
        Return ingredient names shown in the order panel, sorted left-to-right
        by their actual position in the panel so the order matches the game UI.
        Supports duplicate icons — e.g. two milk icons → ['milk', 'milk'].
        """
        panel = self.grab_order_panel()
        # Each entry: (x_position_in_panel, name)
        matches: list[tuple[int, str]] = []

        for name, data in self.ingredients.items():
            if name.startswith("_") or not isinstance(data, dict):
                continue
            tmpl_path = data.get("template", "")
            if CV2_AVAILABLE and os.path.exists(tmpl_path):
                # Returns ALL positions where this icon appears in the panel
                positions = self._template_match_all_positions(panel, tmpl_path)
                for x_pos in positions:
                    matches.append((x_pos, name))
                    if self.cfg["debug"]:
                        print(f"  [MATCH] {name} at x={x_pos} (template)")
            elif data.get("color_hint"):
                if self._color_match(panel, data["color_hint"]):
                    matches.append((-1, name))
                    if self.cfg["debug"]:
                        print(f"  [MATCH] {name} (color, no position)")

        # Sort by x position so we click ingredients left-to-right as shown in the UI
        matches.sort(key=lambda m: m[0])
        ordered = [name for _, name in matches]

        if self.cfg["debug"] and ordered:
            print(f"  [ORDER] Detected sequence: {ordered}")

        return ordered

    def _template_match_all_positions(self, panel: Image.Image, tmpl_path: str) -> list[int]:
        """
        Returns the X coordinate of every non-overlapping match of the template
        within the panel that meets the threshold. This handles duplicate icons
        (e.g. the same ingredient appearing twice in an order).
        """
        panel_cv = cv2.cvtColor(np.array(panel), cv2.COLOR_RGB2BGR)
        tmpl_cv  = cv2.imread(tmpl_path)
        if tmpl_cv is None:
            return []
        ph, pw = panel_cv.shape[:2]
        th, tw = tmpl_cv.shape[:2]
        if th > ph or tw > pw:
            return []

        result = cv2.matchTemplate(panel_cv, tmpl_cv, cv2.TM_CCOEFF_NORMED)
        threshold = self.cfg["match_threshold"]
        x_positions = []

        # Repeatedly find the best match, record it, then suppress that region
        # so the next iteration finds the next-best non-overlapping match.
        result_copy = result.copy()
        while True:
            _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(result_copy)
            if max_val < threshold:
                break
            x_positions.append(max_loc[0])
            # Blank out a region the size of the template around this match
            # so we don't detect the same icon twice
            x1 = max(0, max_loc[0] - tw // 2)
            x2 = min(result_copy.shape[1], max_loc[0] + tw // 2)
            y1 = max(0, max_loc[1] - th // 2)
            y2 = min(result_copy.shape[0], max_loc[1] + th // 2)
            result_copy[y1:y2, x1:x2] = 0.0

        return x_positions

    def _color_match(self, panel: Image.Image, hint_rgb: list, tolerance: int = 40) -> bool:
        arr = np.array(panel.convert("RGB"))
        r, g, b = hint_rgb[:3]
        mask = (
            (np.abs(arr[:, :, 0].astype(int) - r) < tolerance) &
            (np.abs(arr[:, :, 1].astype(int) - g) < tolerance) &
            (np.abs(arr[:, :, 2].astype(int) - b) < tolerance)
        )
        return (mask.sum() / mask.size) > 0.01

    # ── Click & refill ─────────────────────────────────────────────────────────

    def _click_primary(self, name: str):
        data = self.ingredients.get(name, {})
        loc = data.get("primary")
        if not loc:
            print(f"[WARN] No primary location for {name}")
            return
        x, y = loc
        if self.cfg["debug"]:
            print(f"  [CLICK] {name} → ({x}, {y})")
        pyautogui.click(x, y)
        time.sleep(self.cfg["click_delay"])

    def _click_refill(self, name: str):
        data = self.ingredients.get(name, {})
        loc = data.get("refill")
        if not loc:
            return
        x, y = loc
        print(f"  [REFILL] {name} → ({x}, {y})")
        pyautogui.click(x, y)
        time.sleep(self.cfg["refill_delay"])

    def fulfill_order(self, ingredient_names: list[str]):
        """
        Click through all ingredients for a detected order, then serve the drink.

        Refill rules (only applies to ingredients with a "refill" location):
          1. Mid-order: after every Nth click of the same ingredient
             (N = refill_after_uses, default 2), click the refill location.
          2. End-of-order: after the final ingredient is clicked, refill
             every ingredient in this order that has a refill location.
             This restocks them ready for the next order.

        Serve rule:
          After all ingredients and refills are done, click the serve_location
          to hand the drink to the customer — unless every ingredient in the
          order is listed in no_serve_items (e.g. eggroll, tiramisu).
        """
        if not ingredient_names:
            return

        print(f"[ORDER] Fulfilling: {ingredient_names}")
        refill_after = self.cfg["refill_after_uses"]
        no_serve = set(self.cfg.get("no_serve_items", []))

        # Reset use counts for this order
        self._use_counts = {}

        for i, name in enumerate(ingredient_names):
            is_last = (i == len(ingredient_names) - 1)
            has_refill = bool(self.ingredients.get(name, {}).get("refill"))

            # Click the ingredient
            self._click_primary(name)
            self._use_counts[name] = self._use_counts.get(name, 0) + 1

            # Rule 1: mid-order refill every Nth use
            mid_order_refilled = False
            if has_refill and self._use_counts[name] % refill_after == 0:
                print(f"  [INFO] {name} used {self._use_counts[name]}x – mid-order refill")
                self._click_refill(name)
                mid_order_refilled = True

            # Rule 2: end-of-order refill for all refillable ingredients
            if is_last:
                already_refilled = {name} if mid_order_refilled else set()
                for ing in dict.fromkeys(ingredient_names):  # deduplicated, order preserved
                    if ing in already_refilled:
                        continue
                    if self.ingredients.get(ing, {}).get("refill"):
                        print(f"  [INFO] End-of-order refill for {ing}")
                        self._click_refill(ing)
                        already_refilled.add(ing)

        # Serve the drink — skip if every ingredient is a no-serve item
        self._serve_drink(ingredient_names, no_serve)

    def _serve_drink(self, ingredient_names: list[str], no_serve: set):
        """Click the serve location to hand the drink to the customer."""
        # Skip if ALL ingredients in this order are no-serve items
        serveable = [n for n in ingredient_names if n not in no_serve]
        if not serveable:
            print("  [SERVE] Skipped (no-serve order)")
            return

        serve_loc = self.cfg.get("serve_location")
        if not serve_loc:
            print("  [SERVE] No serve location set. Run: python tea_bot.py --set-serve")
            return

        x, y = serve_loc
        print(f"  [SERVE] Clicking drink at ({x}, {y})")
        pyautogui.click(x, y)
        time.sleep(self.cfg["click_delay"])

    # ── Main loop ──────────────────────────────────────────────────────────────

    def run_once(self):
        print("[CYCLE] Scanning order panel…")
        order = self.detect_order_icons()
        if order:
            self.fulfill_order(order)
            print("[CYCLE] Order served – waiting before next cycle…")
            time.sleep(1.5)
        else:
            print("[CYCLE] No order detected.")

    def run_loop(self):
        self.running = True
        print("[BOT] Running. F6 to stop.")
        while self.running:
            try:
                self.run_once()
                time.sleep(self.cfg["cycle_delay"])
            except pyautogui.FailSafeException:
                print("[STOP] Failsafe triggered.")
                self.running = False
            except Exception as e:
                import traceback
                print(f"[ERROR] {e}")
                traceback.print_exc()
                time.sleep(1)

    def stop(self):
        self.running = False
        print("[BOT] Stopped.")

    # ── Region selector ────────────────────────────────────────────────────────

    def set_region_interactive(self):
        print("\n=== Order Panel Region Selector ===")
        print("Current region:", self.cfg["order_panel_region"])

        input("\nHover over the TOP-LEFT corner of the order panel icons,\nthen press ENTER…")
        x1, y1 = pyautogui.position()
        print(f"  ✓ Top-left: ({x1}, {y1})")

        input("Hover over the BOTTOM-RIGHT corner of the order panel icons,\nthen press ENTER…")
        x2, y2 = pyautogui.position()
        print(f"  ✓ Bottom-right: ({x2}, {y2})")

        region = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        self.cfg["order_panel_region"] = region
        print(f"\n✅ Region set to: {region}")

        cfg_path = "bot_config.json"
        saved = {}
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                saved = json.load(f)
        saved["order_panel_region"] = list(region)
        with open(cfg_path, "w") as f:
            json.dump(saved, f, indent=2)
        print(f"   Saved to {cfg_path}")

        preview = ImageGrab.grab(bbox=region)
        preview.save("debug_order_panel.png")
        print("   Preview saved → debug_order_panel.png\n")

    # ── Serve location setter ─────────────────────────────────────────────────

    def set_serve_interactive(self):
        """Hover over the finished drink on the table and press ENTER to record it."""
        print("\n=== Serve Location Setter ===")
        print("Current serve location:", self.cfg.get("serve_location"))
        print("This is the spot on the table you click to hand the drink to the customer.")
        input("\nHover over the FINISHED DRINK on the table, then press ENTER…")
        sx, sy = pyautogui.position()
        print(f"  ✓ Serve location: ({sx}, {sy})")

        self.cfg["serve_location"] = [sx, sy]

        cfg_path = "bot_config.json"
        saved = {}
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                saved = json.load(f)
        saved["serve_location"] = [sx, sy]
        with open(cfg_path, "w") as f:
            json.dump(saved, f, indent=2)
        print(f"   Saved to {cfg_path}\n")

    # ── Ingredient capture wizard ──────────────────────────────────────────────

    def capture_ingredient(self):
        print("\n=== Ingredient Capture Wizard ===")
        name = input("Ingredient name (e.g. brown_sugar): ").strip().lower().replace(" ", "_")
        if not name:
            print("Cancelled.")
            return

        input(f"\nHover over '{name}' icon in the ORDER PANEL, then press ENTER…")
        mx, my = pyautogui.position()
        region = (mx - 30, my - 30, mx + 30, my + 30)
        icon = ImageGrab.grab(bbox=region)
        tmpl_path = os.path.join(self.cfg["template_dir"], f"{name}.png")
        icon.save(tmpl_path)
        print(f"  ✓ Template saved → {tmpl_path}")

        arr = np.array(icon.convert("RGB")).reshape(-1, 3)
        color_hint = arr.mean(axis=0).astype(int).tolist()

        input(f"\nHover over the PRIMARY table location for '{name}', then press ENTER…")
        px, py = pyautogui.position()
        print(f"  ✓ Primary: ({px}, {py})")

        refill = None
        if input("\nDoes this ingredient have a REFILL location? (y/n): ").strip().lower() == "y":
            input(f"Hover over the REFILL location for '{name}', then press ENTER…")
            rx, ry = pyautogui.position()
            refill = [rx, ry]
            print(f"  ✓ Refill: ({rx}, {ry})")

        self.ingredients[name] = {
            "template":   tmpl_path,
            "primary":    [px, py],
            "refill":     refill,
            "color_hint": color_hint,
        }
        self._save_ingredients()
        print(f"\n✅ '{name}' added!\n")


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL HOTKEY CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────

def start_with_hotkeys(bot: TeaBot):
    """
    Register global hotkeys that fire regardless of which window is focused.

    Uses 'keyboard' library if available
    Falls back to 'pynput'
    """

    print("\n[READY] Global hotkeys active:")
    print("  F6 – Toggle automation loop ON/OFF")
    print("  F7 – Capture a new ingredient")
    print("  F8 – Quit\n")

    loop_thread: threading.Thread | None = None

    def toggle_loop():
        nonlocal loop_thread
        if bot.running:
            bot.stop()
            loop_thread = None
        else:
            loop_thread = threading.Thread(target=bot.run_loop, daemon=True)
            loop_thread.start()

    def do_capture():
        threading.Thread(target=bot.capture_ingredient, daemon=True).start()

    def do_quit():
        bot.stop()
        os._exit(0)

    # ── Branch 1: 'keyboard' library (preferred) ──────────────────────────────
    if KEYBOARD_LIB:
        print("[INFO] Using 'keyboard' library for global hotkeys.")
        _kb.add_hotkey("f6", toggle_loop, suppress=False)
        _kb.add_hotkey("f7", do_capture,  suppress=False)
        _kb.add_hotkey("f8", do_quit,     suppress=False)
        _kb.wait("f8")  # block main thread until F8 quit
        return

    # ── Branch 2: pynput fallback ─────────────────────────────────────────────
    if PYNPUT_AVAILABLE:
        print("[INFO] Using 'pynput' for global hotkeys.")
        print("       For more reliable global support: pip install keyboard")

        def on_press(key):
            try:
                if key == _pynput.Key.f6:
                    toggle_loop()
                elif key == _pynput.Key.f7:
                    do_capture()
                elif key == _pynput.Key.f8:
                    do_quit()
            except Exception as e:
                print(f"[HOTKEY ERROR] {e}")

        with _pynput.Listener(on_press=on_press) as listener:
            listener.join()
        return

    print("[ERROR] No hotkey library available. Run with --loop instead.")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    bot = TeaBot()

    if "--set-region" in sys.argv:
        bot.set_region_interactive()
    elif "--set-serve" in sys.argv:
        bot.set_serve_interactive()
    elif "--capture" in sys.argv:
        bot.capture_ingredient()
    elif "--once" in sys.argv:
        bot.run_once()
    elif "--loop" in sys.argv:
        bot.run_loop()
    else:
        start_with_hotkeys(bot)