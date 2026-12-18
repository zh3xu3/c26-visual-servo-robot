#!/usr/bin/env python3
"""LocateAnything Vision Detector Server with GUI for C26.

Runs on desktop (Windows, RTX 4070 SUPER).
Loads LocateAnything-3B model, serves object detection via TCP socket.
Includes tkinter GUI for camera feed display and target selection.

Protocol:
  Request:  4-byte big-endian length + JSON {target, image_base64}
  Response: 4-byte big-endian length + JSON {found, bbox, center, confidence, label}

Usage:
  python vila_detector_server.py --model nvidia/LocateAnything-3B --port 5555
  # or from ModelScope:
  python vila_detector_server.py --model nv-community/LocateAnything-3B --port 5555
"""
import argparse
import base64
import io
import json
import re
import socket
import struct
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk


# ── LocateAnything model wrapper ────────────────────────────────────

class LocateAnythingDetector:
    """LocateAnything-3B visual grounding model (NVIDIA).

    Uses Parallel Box Decoding for fast bounding box prediction.
    Output coordinates are normalized to [0, 1000].
    """

    def __init__(self, model_id: str, device: str = "cuda"):
        print(f"[LA] Loading model: {model_id}")
        print("[LA] This may take several minutes on first run (downloading weights)...")

        from transformers import AutoModel, AutoTokenizer, AutoProcessor

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device).eval()
        self.device = device
        print(f"[LA] Model loaded on {device}")

    @torch.no_grad()
    def detect(self, image: Image.Image, target: str) -> dict:
        """Run LocateAnything inference to locate target in image.

        Returns dict with keys: found, bbox, center, confidence, label
        """
        # Use ground_single prompt template for single-instance grounding
        prompt = f"Locate a single instance that matches the following description: {target}."

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]},
        ]

        text = self.processor.py_apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to(self.device)

        pixel_values = inputs["pixel_values"].to(torch.bfloat16)
        input_ids = inputs["input_ids"]
        image_grid_hws = inputs.get("image_grid_hws", None)

        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            image_grid_hws=image_grid_hws,
            tokenizer=self.tokenizer,
            max_new_tokens=2048,
            use_cache=True,
            generation_mode="hybrid",
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=False,
        )

        answer = response[0] if isinstance(response, tuple) else response
        return self._parse_output(answer, image.size)

    def _parse_output(self, text: str, img_size: tuple) -> dict:
        """Parse LocateAnything output to extract bounding box.

        Output format: <box><x1><y1><x2><y2></box>
        Coordinates are normalized integers in [0, 1000].
        """
        w, h = img_size

        # Parse <box><x1><y1><x2><y2></box> pattern
        boxes = []
        for m in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", text):
            x1, y1, x2, y2 = [int(g) for g in m.groups()]
            # Convert from [0,1000] to [0,1] normalized
            boxes.append([
                x1 / 1000.0, y1 / 1000.0,
                x2 / 1000.0, y2 / 1000.0,
            ])

        if boxes:
            # Take the first (most confident) box
            bbox = boxes[0]
            # Clamp to [0, 1]
            bbox = [max(0, min(1, v)) for v in bbox]

            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2

            return {
                "found": True,
                "bbox": bbox,
                "center": [cx, cy],
                "confidence": 0.90,
                "label": "",
                "raw_output": text.strip(),
            }

        return {
            "found": False,
            "bbox": None,
            "center": None,
            "confidence": 0.0,
            "label": "",
            "raw_output": text.strip(),
        }


# ── Vision GUI (tkinter) ────────────────────────────────────────────

class VisionGUI:
    """tkinter-based GUI for camera feed display and target selection."""

    def __init__(self):
        self._target = ""
        self._target_lock = threading.Lock()
        self._frame = None
        self._frame_lock = threading.Lock()
        self._result = None
        self._running = True

        # Start GUI in main thread
        self._root = None
        self._img_label = None
        self._target_entry = None
        self._status_label = None
        self._target_display = None

    def start(self):
        """Start the GUI (must run in main thread)."""
        self._root = tk.Tk()
        self._root.title("C26 Vision Control")
        self._root.geometry("900x700")
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Main frame
        main_frame = ttk.Frame(self._root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Image display
        img_frame = ttk.LabelFrame(main_frame, text="Camera Feed", padding=5)
        img_frame.pack(fill=tk.BOTH, expand=True)

        self._img_label = ttk.Label(img_frame)
        self._img_label.pack(fill=tk.BOTH, expand=True)

        # Control panel
        ctrl_frame = ttk.LabelFrame(main_frame, text="Target Control", padding=10)
        ctrl_frame.pack(fill=tk.X, pady=(10, 0))

        # Target input
        input_frame = ttk.Frame(ctrl_frame)
        input_frame.pack(fill=tk.X)

        ttk.Label(input_frame, text="Target:").pack(side=tk.LEFT)
        self._target_entry = ttk.Entry(input_frame, width=40)
        self._target_entry.pack(side=tk.LEFT, padx=(10, 10), fill=tk.X, expand=True)
        self._target_entry.bind("<Return>", self._set_target)

        ttk.Button(input_frame, text="Set", command=self._set_target).pack(side=tk.LEFT)

        # Current target display
        self._target_display = ttk.Label(ctrl_frame, text="Current target: (none)",
                                          font=("", 12, "bold"))
        self._target_display.pack(pady=(10, 0))

        # Status
        self._status_label = ttk.Label(ctrl_frame, text="Status: Waiting for connection...",
                                        foreground="gray")
        self._status_label.pack(pady=(5, 0))

        # Start periodic GUI update
        self._update_gui()

    def _set_target(self, event=None):
        """Set the target from the entry field."""
        target = self._target_entry.get().strip()
        if target:
            with self._target_lock:
                self._target = target
            self._target_display.config(text=f"Current target: {target}")
            self._target_entry.delete(0, tk.END)
            print(f"[GUI] Target set to: '{target}'")

    def _on_close(self):
        """Handle window close."""
        self._running = False
        if self._root:
            self._root.destroy()

    def _update_gui(self):
        """Periodic GUI update (runs in main thread)."""
        if not self._running:
            return

        with self._frame_lock:
            if self._frame is not None:
                # Convert PIL image to PhotoImage
                # Resize to fit window
                img = self._frame.copy()
                img.thumbnail((850, 500), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self._img_label.config(image=photo)
                self._img_label.image = photo  # Keep reference

                # Update status
                if self._result:
                    if self._result.get("found"):
                        self._status_label.config(
                            text=f"Status: Target found! Center: {self._result.get('center', [0,0])[0]:.2f}, {self._result.get('center', [0,0])[1]:.2f}",
                            foreground="green"
                        )
                    else:
                        self._status_label.config(
                            text="Status: Target not found",
                            foreground="red"
                        )

        # Schedule next update
        if self._running:
            self._root.after(50, self._update_gui)  # 20 FPS

    def update_frame(self, frame_pil: Image.Image, result: dict = None, target: str = ""):
        """Update the displayed frame with optional bbox overlay.

        Args:
            frame_pil: PIL Image (RGB)
            result: Detection result dict with bbox, center, etc.
            target: Target name to display
        """
        # Create a copy for drawing
        display = frame_pil.copy()
        draw = ImageDraw.Draw(display)
        w, h = display.size

        # Draw bbox if found
        if result and result.get("found") and result.get("bbox"):
            bbox = result["bbox"]
            x1 = int(bbox[0] * w)
            y1 = int(bbox[1] * h)
            x2 = int(bbox[2] * w)
            y2 = int(bbox[3] * h)

            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)

            # Draw center point
            cx, cy = result.get("center", [0.5, 0.5])
            cx_px = int(cx * w)
            cy_px = int(cy * h)
            draw.ellipse([cx_px - 5, cy_px - 5, cx_px + 5, cy_px + 5], fill="red")

            # Draw label
            label = f"{target} ({result.get('confidence', 0):.2f})"
            draw.text((x1, y1 - 20), label, fill="lime")
        else:
            # Not found indicator
            draw.text((10, 10), "Target not found", fill="red")

        # Draw target info
        with self._target_lock:
            gui_target = self._target
        if gui_target:
            draw.text((10, h - 30), f"GUI Target: {gui_target}", fill="yellow")

        with self._frame_lock:
            self._frame = display
            self._result = result

    def get_target(self) -> str:
        """Get the current target from GUI."""
        with self._target_lock:
            return self._target

    def stop(self):
        """Stop the GUI."""
        self._running = False
        if self._root:
            self._root.destroy()

    def mainloop(self):
        """Run the GUI main loop."""
        if self._root:
            self._root.mainloop()


# ── TCP Server ──────────────────────────────────────────────────────

def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Receive exactly n bytes."""
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("Socket closed")
        data += chunk
    return data


def recv_message(sock: socket.socket) -> dict:
    """Receive a length-prefixed JSON message."""
    length_bytes = recv_exact(sock, 4)
    length = struct.unpack(">I", length_bytes)[0]
    if length > 10 * 1024 * 1024:  # 10MB max
        raise ValueError(f"Message too large: {length}")
    data = recv_exact(sock, length)
    return json.loads(data.decode("utf-8"))


def send_message(sock: socket.socket, msg: dict):
    """Send a length-prefixed JSON message."""
    data = json.dumps(msg).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


def handle_client(sock: socket.socket, addr, detector: LocateAnythingDetector, gui: VisionGUI):
    """Handle a single client connection."""
    print(f"[Server] Client connected: {addr}")
    try:
        while True:
            req = recv_message(sock)
            pi_target = req.get("target", "")
            img_b64 = req.get("image_base64", "")

            if not img_b64:
                send_message(sock, {"found": False, "error": "Missing image"})
                continue

            # Use GUI target if set, otherwise use Pi's target
            gui_target = gui.get_target()
            target = gui_target if gui_target else pi_target

            if not target:
                send_message(sock, {"found": False, "error": "No target specified"})
                continue

            # Decode image
            img_bytes = base64.b64decode(img_b64)
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            # Run detection
            result = detector.detect(image, target)
            print(f"[LA] target='{target}' (gui='{gui_target}', pi='{pi_target}') "
                  f"→ found={result['found']}, center={result.get('center')}")

            # Update GUI display
            gui.update_frame(image, result, target)

            # Send response (use the actual target used for detection)
            response = {**result, "target_used": target}
            send_message(sock, response)

    except (ConnectionError, BrokenPipeError):
        pass
    finally:
        print(f"[Server] Client disconnected: {addr}")
        sock.close()


def run_server(detector: LocateAnythingDetector, gui: VisionGUI, host: str, port: int):
    """Run the TCP server in a background thread."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    print(f"[Server] Listening on {host}:{port}")

    try:
        while gui._running:
            try:
                server.settimeout(1.0)
                client_sock, addr = server.accept()
                t = threading.Thread(target=handle_client,
                                     args=(client_sock, addr, detector, gui),
                                     daemon=True)
                t.start()
            except socket.timeout:
                continue
    except Exception as e:
        print(f"[Server] Error: {e}")
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description="LocateAnything Vision Detector Server with GUI")
    parser.add_argument("--model", default="nvidia/LocateAnything-3B",
                        help="HuggingFace or ModelScope model ID")
    parser.add_argument("--port", type=int, default=5555,
                        help="TCP listen port")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Bind address")
    parser.add_argument("--no-gui", action="store_true",
                        help="Disable GUI (headless mode)")
    args = parser.parse_args()

    # Load model
    detector = LocateAnythingDetector(args.model)

    # Start GUI
    if args.no_gui:
        # Headless mode - just run server
        class DummyGUI:
            def update_frame(self, *a, **kw): pass
            def get_target(self): return ""
            def stop(self): pass
            _running = True
        gui = DummyGUI()
        run_server(detector, gui, args.host, args.port)
    else:
        # GUI mode
        gui = VisionGUI()

        # Start server in background thread
        server_thread = threading.Thread(
            target=run_server,
            args=(detector, gui, args.host, args.port),
            daemon=True
        )
        server_thread.start()

        # Run GUI in main thread (required for tkinter)
        try:
            gui.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
            gui.stop()


if __name__ == "__main__":
    main()
