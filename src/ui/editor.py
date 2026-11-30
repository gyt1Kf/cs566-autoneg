"""Desktop film negative editor. Run with python src/gui.py."""
import math
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from color_correction import correct_color_exposure, save_rgb
from negative_inversion import (
    estimate_parameters,
    invert_negative,
    linear_to_srgb,
    load_image,
)
from refinement import suggest_regions
from restoration import restore_image
from scan_preparation import prepare_scan

from .neutral_reference import RefineDialog


class Editor:
    def __init__(self, root):
        self.root = root
        root.title("AutoNeg")
        root.geometry("1040x700")
        root.minsize(740, 490)
        root.configure(bg="#171717")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", background="#303030", foreground="white",
                        borderwidth=0, padding=(14, 10), font=("Helvetica", 12))
        style.map("TButton", background=[("active", "#484848")],
                  foreground=[("disabled", "#888888")])
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.input = self.pixels = self.preview = self.bounds = None
        self.original_scan = self.film_base = None
        self.selecting = self.start = None
        self.busy = False
        self.stage = "Open scan"
        self.bar = tk.Frame(root, bg="#171717", padx=18, pady=12)
        self.bar.pack(fill="x")
        self.label(self.bar, "AutoNeg", 19).pack(side="left")
        self.name = self.label(self.bar, "", 12)
        self.name.pack(side="left", padx=18)
        self.open_button = ttk.Button(self.bar, text="Open scan…", command=self.open)
        self.open_button.pack(side="right")
        self.encoding = tk.StringVar(value="Auto")
        ttk.Combobox(self.bar, textvariable=self.encoding, values=("Auto", "Linear", "sRGB"),
                     state="readonly", width=7).pack(side="right", padx=10)
        self.label(self.bar, "Encoding", 12).pack(side="right")
        self.canvas = tk.Canvas(root, bg="#101010", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.footer = tk.Frame(root, bg="#171717", padx=18, pady=16)
        self.footer.pack(fill="x")
        self.title = self.label(self.footer, "", 16)
        self.title.pack(side="left")
        self.actions = tk.Frame(self.footer, bg="#171717")
        self.actions.pack(side="right")
        self.controls()
        root.bind("<Escape>", lambda _: self.cancel_selection())
        root.protocol("WM_DELETE_WINDOW", self.close)

    @staticmethod
    def label(parent, title, size):
        return tk.Label(parent, text=title, font=("Helvetica", size), fg="#eeeeee", bg="#171717")

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def controls(self):
        for child in self.actions.winfo_children():
            child.destroy()
        self.title.config(text=self.stage)
        choices = {
            "Prepare scan": [("Auto trim", self.trim), ("Crop", self.select_crop),
                             ("Rotate ↻", self.rotate), ("Reset", self.reset_scan),
                             ("Continue", self.prepared)],
            "Select crop": [("Cancel", self.cancel_selection)],
            "Inversion": [("Auto", self.invert), ("Select area", self.select)],
            "Select bare film base": [("Cancel", self.cancel_selection)],
            "Color correction": [("Correct color", self.correct)],
            "Remove scratches and dust?": [("No · Keep", self.skip_restoration), ("Yes · Remove", self.restore)],
            "Export": [("Select neutral reference…", self.refine), ("Save PNG…", self.save)],
        }
        for title, command in choices.get(self.stage, []):
            ttk.Button(self.actions, text=title, command=command).pack(side="left", padx=4)

    def work(self, label, operation, done):
        self.busy = True
        self.open_button.state(["disabled"])
        for button in self.actions.winfo_children():
            button.state(["disabled"])
        self.title.config(text=label)
        future = self.pool.submit(operation)

        def poll():
            if not future.done():
                self.root.after(60, poll)
                return
            self.busy = False
            self.open_button.state(["!disabled"])
            try:
                done(future.result())
            except Exception as error:
                messagebox.showerror("AutoNeg", str(error), parent=self.root)
            self.controls()

        self.root.after(60, poll)

    def open(self):
        name = filedialog.askopenfilename(parent=self.root, title="Select a film negative",
            filetypes=[("Film scans", "*.png *.jpg *.jpeg *.tif *.tiff *.npy"), ("All files", "*")])
        if not name:
            return
        path = Path(name)

        def loaded(result):
            self.input = path
            self.original_scan = result[0]
            self.film_base = tuple(np.percentile(result[0], 99.9, axis=(0, 1)))
            self.name.config(text=path.name)
            self.show(result, "Prepare scan")

        encoding = self.encoding.get().lower()
        if encoding == "auto":
            encoding = "srgb" if path.suffix.lower() in {".jpg", ".jpeg"} else "linear"
        self.work("Opening scan…", lambda: self.process(load_image(path, encoding)), loaded)

    def trim(self):
        self.work("Trimming borders…", lambda: self.process(prepare_scan(self.pixels).image),
                  lambda result: self.show(result, "Prepare scan"))

    def rotate(self):
        self.work("Rotating…", lambda: self.process(
            prepare_scan(self.pixels, automatic=False, rotation=90).image),
            lambda result: self.show(result, "Prepare scan"))

    def reset_scan(self):
        self.show(self.process(self.original_scan), "Prepare scan")
        self.controls()

    def prepared(self):
        self.stage = "Inversion"
        self.controls()

    def select_crop(self):
        self.selecting = "crop"
        self.stage = "Select crop"
        self.canvas.config(cursor="crosshair")
        self.controls()

    @staticmethod
    def process(pixels):
        # Sample the display copy only. All processing uses the full resolution array.
        stride = max(1, math.ceil(max(pixels.shape[:2]) / 2000))
        small = pixels[::stride, ::stride]
        if small.dtype != np.uint8:
            small = np.round(linear_to_srgb(np.clip(small, 0, 1)) * 255).astype(np.uint8)
        return pixels, Image.fromarray(small)

    def show(self, result, stage):
        self.pixels, self.preview = result
        self.stage = stage
        self.selecting = self.start = None
        self.canvas.config(cursor="")
        self.draw()

    def draw(self, event=None):
        self.canvas.delete("all")
        self.start = None
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.preview is None:
            self.canvas.create_text(w/2, h/2, text="Open a film negative to begin",
                                    fill="#aaaaaa", font=("Helvetica", 16))
            return
        ih, iw = self.pixels.shape[:2]
        scale = min(w/iw, h/ih)
        size = max(1, round(iw*scale)), max(1, round(ih*scale))
        self.photo = ImageTk.PhotoImage(self.preview.resize(size, Image.Resampling.BILINEAR))
        x, y = (w-size[0])//2, (h-size[1])//2
        self.bounds = x, y, *size
        self.canvas.create_image(x, y, anchor="nw", image=self.photo)

    def select(self):
        self.selecting = "base"
        self.stage = "Select bare film base"
        self.canvas.config(cursor="crosshair")
        self.controls()

    def cancel_selection(self):
        if self.selecting and not self.busy:
            stage = "Prepare scan" if self.selecting == "crop" else "Inversion"
            self.show((self.pixels, self.preview), stage)
            self.controls()

    def press(self, event):
        if self.selecting and not self.busy:
            x, y, w, h = self.bounds
            if x <= event.x < x+w and y <= event.y < y+h:
                self.start = event.x, event.y

    def endpoint(self, event):
        x, y, w, h = self.bounds
        return min(max(x, event.x), x+w), min(max(y, event.y), y+h)

    def motion(self, event):
        if self.start:
            self.canvas.delete("roi")
            self.canvas.create_rectangle(*self.start, *self.endpoint(event),
                                         outline="white", width=2, dash=(5, 3), tags="roi")

    def release(self, event):
        if self.start is None:
            return
        a, b = self.start
        c, d = self.endpoint(event)
        self.start = None
        if a == c or b == d:
            return
        x, y, w, h = self.bounds
        ih, iw = self.pixels.shape[:2]
        left, top = (min(a,c)-x)*iw//w, (min(b,d)-y)*ih//h
        right, bottom = math.ceil((max(a,c)-x)*iw/w), math.ceil((max(b,d)-y)*ih/h)
        roi = (left, top, right-left, bottom-top)
        if self.selecting == "crop":
            self.work("Cropping…", lambda: self.process(prepare_scan(self.pixels, crop=roi).image),
                      lambda result: self.show(result, "Prepare scan"))
        else:
            self.invert(roi)

    def invert(self, roi=None):
        def run():
            params = estimate_parameters(self.pixels, base_roi=roi,
                                         dmin=self.film_base if roi is None else None)
            return self.process(invert_negative(self.pixels, params))
        self.work("Inverting…", run, lambda result: self.show(result, "Color correction"))

    def correct(self):
        self.work("Correcting color…", lambda: self.process(correct_color_exposure(self.pixels)),
                  lambda result: self.show(result, "Remove scratches and dust?"))

    def restore(self):
        self.work("Removing dust and scratches…", lambda: self.process(restore_image(self.pixels).image),
                  self.restored)

    def restored(self, result):
        self.show(result, "Export")
        self.root.after_idle(self.refine)

    def skip_restoration(self):
        self.stage = "Export"
        self.refine()

    def refine(self):
        def open_dialog(data):
            RefineDialog(self.root, data, self.apply_refinement)
        self.work("Finding outlines…", lambda: suggest_regions(self.pixels), open_dialog)

    def apply_refinement(self, adjustment):
        self.work("Applying color…", lambda: self.process(adjustment(self.pixels)),
                  lambda result: self.show(result, "Export"))

    def save(self):
        name = filedialog.asksaveasfilename(parent=self.root, title="Save final image",
            defaultextension=".png", filetypes=[("PNG image", "*.png")],
            initialfile=self.input.stem + "_positive.png")
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() != ".png" or path.resolve() == self.input.resolve() or (
                path.exists() and path.samefile(self.input)):
            messagebox.showerror("Save PNG", "Choose a PNG path different from the input scan.")
            return

        def saved(_):
            self.name.config(text="Saved · " + str(path))
            self.stage = "Export"

        self.work("Saving…", lambda: save_rgb(path, self.pixels), saved)


def main():
    root = tk.Tk()
    Editor(root)
    root.mainloop()
