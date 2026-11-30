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
from scan_analysis import estimate_film_base

from .neutral_reference import RefineDialog


BG = "#111318"
PANEL = "#191d25"
PANEL_LIGHT = "#222833"
BORDER = "#303744"
TEXT = "#f1f3f6"
MUTED = "#9ba5b5"
ACCENT = "#78a9ff"
ACCENT_HOVER = "#91b9ff"
SUCCESS = "#75c99b"


class Editor:
    def __init__(self, root):
        self.root = root

        root.title("AutoNeg | Film Negative Restoration")
        root.geometry("1200x780")
        root.minsize(850, 600)
        root.configure(bg=BG)

        self.pool = ThreadPoolExecutor(max_workers=1)

        self.input = None
        self.pixels = None
        self.preview = None
        self.bounds = None
        self.original_scan = None
        self.film_base = None

        self.selecting = None
        self.start = None
        self.busy = False
        self.stage = "Open scan"

        self.setup_styles()
        self.build_interface()
        self.controls()

        root.bind("<Escape>", lambda _: self.cancel_selection())
        root.protocol("WM_DELETE_WINDOW", self.close)

    def setup_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "TButton",
            background=PANEL_LIGHT,
            foreground=TEXT,
            borderwidth=0,
            padding=(12, 9),
            font=("Helvetica", 10),
        )

        style.map(
            "TButton",
            background=[
                ("active", "#343e4d"),
                ("disabled", PANEL),
            ],
            foreground=[
                ("disabled", "#69717d"),
            ],
        )

        style.configure(
            "Accent.TButton",
            background="#3978d6",
            foreground="white",
            padding=(14, 10),
            font=("Helvetica", 10, "bold"),
        )

        style.map(
            "Accent.TButton",
            background=[
                ("active", "#518ce8"),
                ("disabled", "#39475c"),
            ],
        )

        style.configure(
            "TCombobox",
            fieldbackground=PANEL_LIGHT,
            background=PANEL_LIGHT,
            foreground=TEXT,
            arrowcolor=TEXT,
            borderwidth=0,
            padding=5,
        )

    @staticmethod
    def make_label(parent, text, size=10, color=TEXT, bold=False):
        weight = "bold" if bold else "normal"

        return tk.Label(
            parent,
            text=text,
            font=("Helvetica", size, weight),
            fg=color,
            bg=parent.cget("bg"),
        )

    def make_button(self, parent, text, command, primary=False):
        style = "Accent.TButton" if primary else "TButton"

        return ttk.Button(
            parent,
            text=text,
            command=command,
            style=style,
        )

    def build_interface(self):

        self.topbar = tk.Frame(
            self.root,
            bg=PANEL,
            height=72,
            padx=24,
            pady=12,
        )
        self.topbar.pack(fill="x")
        self.topbar.pack_propagate(False)

        brand = tk.Frame(self.topbar, bg=PANEL)
        brand.pack(side="left", fill="y")

        self.make_label(
            brand, "AutoNeg", 21, TEXT, True
        ).pack(anchor="w")

        self.make_label(
            brand,
            "FILM NEGATIVE RESTORATION",
            8,
            MUTED,
        ).pack(anchor="w")

        right = tk.Frame(self.topbar, bg=PANEL)
        right.pack(side="right", fill="y")

        self.name = self.make_label(
            right, "No image loaded", 9, MUTED
        )
        self.name.pack(side="left", padx=(0, 18))

        self.encoding = tk.StringVar(value="Auto")

        self.make_label(
            right, "Encoding", 9, MUTED
        ).pack(side="left", padx=(0, 6))

        ttk.Combobox(
            right,
            textvariable=self.encoding,
            values=("Auto", "Linear", "sRGB"),
            state="readonly",
            width=8,
        ).pack(side="left", padx=(0, 12))

        self.open_button = self.make_button(
            right,
            "＋  Open scan",
            self.open,
            primary=True,
        )
        self.open_button.pack(side="left")
        self.workspace = tk.Frame(self.root, bg=BG)
        self.workspace.pack(fill="both", expand=True, padx=20, pady=18)

        self.sidebar = tk.Frame(
            self.workspace,
            bg=PANEL,
            width=225,
            padx=16,
            pady=18,
        )
        self.sidebar.pack(side="left", fill="y", padx=(0, 16))
        self.sidebar.pack_propagate(False)

        self.stage_labels = {}


        steps = [
            ("Prepare scan", "01"),
            ("Inversion", "02"),
            ("Color correction", "03"),
            ("Remove scratches and dust?", "04"),
            ("Export", "05"),
        ]

        for stage, number in steps:
            item = tk.Frame(self.sidebar, bg=PANEL, pady=12)
            item.pack(fill="x")

            number_label = tk.Label(
                item,
                text=number,
                font=("Helvetica", 10, "bold"),
                fg=MUTED,
                bg=PANEL_LIGHT,
                width=3,
                pady=7,
            )
            number_label.pack(side="left", padx=(0, 12))

            title = tk.Label(
                item,
                text=stage.replace("?", ""),
                font=("Helvetica", 10, "bold"),
                fg=TEXT,
                bg=PANEL,
                anchor="w",
            )
            title.pack(side="left", fill="x")

            self.stage_labels[stage] = (
                item, number_label, title
            )

        tk.Frame(
            self.sidebar,
            bg=BORDER,
            height=1,
        ).pack(fill="x", pady=18)

        self.content = tk.Frame(self.workspace, bg=BG)
        self.content.pack(side="left", fill="both", expand=True)

        heading = tk.Frame(self.content, bg=BG)
        heading.pack(fill="x", pady=(0, 12))

        self.make_label(
            heading, "Image Preview", 16, TEXT, True
        ).pack(side="left")

        self.preview_status = self.make_label(
            heading, "Waiting for scan", 9, MUTED
        )
        self.preview_status.pack(side="right")

        preview_frame = tk.Frame(
            self.content,
            bg=PANEL,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        preview_frame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            preview_frame,
            bg="#0c0e12",
            highlightthickness=0,
            cursor="arrow",
        )
        self.canvas.pack(fill="both", expand=True, padx=1, pady=1)

        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        self.bottom = tk.Frame(
            self.root,
            bg=PANEL,
            padx=22,
            pady=16,
        )
        self.bottom.pack(fill="x")

        self.bottom_left = tk.Frame(self.bottom, bg=PANEL)
        self.bottom_left.pack(side="left", fill="y")

        self.stage_title = self.make_label(
            self.bottom_left,
            "Open a scan to begin",
            13,
            TEXT,
            True,
        )
        self.stage_title.pack(anchor="w")

        self.stage_description = self.make_label(
            self.bottom_left,
            "Your processing controls will appear here.",
            9,
            MUTED,
        )
        self.stage_description.pack(anchor="w", pady=(4, 0))

        self.actions = tk.Frame(self.bottom, bg=PANEL)
        self.actions.pack(side="right")

    def controls(self):
        for child in self.actions.winfo_children():
            child.destroy()

        descriptions = {
            "Open scan": "Load a scanned film negative.",
            "Prepare scan": "Prepare the image before inversion.",
            "Select crop": "Drag across the image to select a crop.",
            "Inversion": "Convert the film negative into a positive image.",
            "Select bare film base": "Select an area of unexposed film.",
            "Color correction": "Automatically balance color and exposure.",
            "Remove scratches and dust?": "Choose whether to restore damaged areas.",
            "Export": "Refine the colors and save your final image.",
        }

        self.stage_title.config(text=self.stage)
        self.stage_description.config(
            text=descriptions.get(self.stage, "")
        )

        active_stage = (
            "Remove scratches and dust?"
            if self.stage == "Remove scratches and dust?"
            else self.stage
        )

        stage_order = [
            "Prepare scan",
            "Inversion",
            "Color correction",
            "Remove scratches and dust?",
            "Export",
        ]

        active_index = (
            stage_order.index(active_stage)
            if active_stage in stage_order
            else -1
        )

        for index, stage in enumerate(stage_order):
            item, number, title = self.stage_labels[stage]

            if index == active_index:
                number.config(bg="#3978d6", fg="white")
                title.config(fg=ACCENT)
            elif index < active_index:
                number.config(bg="#244936", fg=SUCCESS)
                title.config(fg=SUCCESS)
            else:
                number.config(bg=PANEL_LIGHT, fg=MUTED)
                title.config(fg=TEXT)

        choices = {
            "Open scan": [
                ("Open scan", self.open, True),
            ],
            "Prepare scan": [
                ("Auto trim", self.trim, False),
                ("Crop image", self.select_crop, False),
                ("Rotate ↻", self.rotate, False),
                ("Reset", self.reset_scan, False),
                ("Continue →", self.prepared, True),
            ],
            "Select crop": [
                ("Cancel", self.cancel_selection, False),
            ],
            "Inversion": [
                ("Select film base", self.select, False),
                ("Auto invert", self.invert, True),
            ],
            "Select bare film base": [
                ("Cancel", self.cancel_selection, False),
            ],
            "Color correction": [
                ("Correct colors →", self.correct, True),
            ],
            "Remove scratches and dust?": [
                ("Keep image", self.skip_restoration, False),
                ("Remove damage", self.restore, True),
            ],
            "Export": [
                ("Neutral reference", self.refine, False),
                ("Save PNG", self.save, True),
            ],
        }

        for text, command, primary in choices.get(self.stage, []):
            self.make_button(
                self.actions,
                text,
                command,
                primary,
            ).pack(side="left", padx=4)

    def work(self, label, operation, done):
        self.busy = True
        self.open_button.state(["disabled"])
        for button in self.actions.winfo_children():
            button.state(["disabled"])

        self.stage_title.config(text=label)
        self.preview_status.config(text="Processing…")

        future = self.pool.submit(operation)

        def poll():
            if not future.done():
                self.root.after(60, poll)
                return
            self.busy = False
            self.open_button.state(["!disabled"])
            try:
                done(future.result())
                self.preview_status.config(text="Ready")
            except Exception as error:
                self.preview_status.config(text="Processing failed")
                messagebox.showerror(
                    "AutoNeg",
                    str(error),
                    parent=self.root,
                )

            self.controls()

        self.root.after(60, poll)

    def open(self):

        if self.busy:
            return

        name = filedialog.askopenfilename(
            parent=self.root,
            title="Select a film negative",
            filetypes=[
                ("Film scans", "*.png *.jpg *.jpeg *.tif *.tiff *.npy"),
                ("All files", "*"),
            ],
        )

        if not name:
            return
        path = Path(name)

        def loaded(result):
            self.input = path
            self.original_scan = result[0]

            self.film_base, self.film_base_source = estimate_film_base(result[0])

            self.name.config(text=path.name)
            self.show(result, "Prepare scan")

        encoding = self.encoding.get().lower()
        if encoding == "auto":
            encoding = (
                "srgb"
                if path.suffix.lower() in {".jpg", ".jpeg"}
                else "linear"
            )

        self.work(
            "Opening scan…",
            lambda: self.process(load_image(path, encoding)),
            loaded,
        )

    def trim(self):

        self.work(
            "Trimming borders…",
            lambda: self.process(prepare_scan(self.pixels).image),
            lambda result: self.show(result, "Prepare scan"),
        )

    def rotate(self):

        self.work(
            "Rotating…",
            lambda: self.process(
                prepare_scan(
                    self.pixels,
                    automatic=False,
                    rotation=90,
                ).image
            ),
            lambda result: self.show(result, "Prepare scan"),
        )

    def reset_scan(self):
        self.show(
            self.process(self.original_scan),
            "Prepare scan",
        )

        self.controls()

    def prepared(self):
        self.stage = "Inversion"
        self.controls()

    @staticmethod
    def process(pixels):
        stride = max(
            1,
            math.ceil(max(pixels.shape[:2]) / 2000),
        )

        small = pixels[::stride, ::stride]
        if small.dtype != np.uint8:
            small = np.round(
                linear_to_srgb(np.clip(small, 0, 1)) * 255
            ).astype(np.uint8)

        return pixels, Image.fromarray(small)

    def show(self, result, stage):
        self.pixels, self.preview = result
        self.stage = stage

        self.selecting = None
        self.start = None
        self.canvas.config(cursor="arrow")

        self.draw()
        self.controls()

    def draw(self, event=None):
        self.canvas.delete("all")
        self.start = None

        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        if self.preview is None:
            self.canvas.create_text(
                width / 2,
                height / 2 - 12,
                text="AutoNeg",
                fill=TEXT,
                font=("Helvetica", 25, "bold"),
            )
            self.canvas.create_text(
                width / 2,
                height / 2 + 24,
                text="Open a film negative to begin",
                fill=MUTED,
                font=("Helvetica", 11),
            )

            return

        image_height, image_width = self.pixels.shape[:2]

        scale = min(
            width / image_width,
            height / image_height,
        )

        size = (
            max(1, round(image_width * scale)),
            max(1, round(image_height * scale)),
        )

        resized = self.preview.resize(
            size,
            Image.Resampling.LANCZOS,
        )

        self.photo = ImageTk.PhotoImage(resized)

        x = (width - size[0]) // 2
        y = (height - size[1]) // 2

        self.bounds = (x, y, *size)

        self.canvas.create_image(
            x,
            y,
            anchor="nw",
            image=self.photo,
        )

    def select_crop(self):

        self.selecting = "crop"
        self.stage = "Select crop"

        self.canvas.config(cursor="crosshair")
        self.controls()

    def select(self):
        self.selecting = "base"
        self.stage = "Select bare film base"
        self.canvas.config(cursor="crosshair")
        self.controls()

    def cancel_selection(self):
        if self.selecting and not self.busy:

            stage = (
                "Prepare scan"
                if self.selecting == "crop"
                else "Inversion"
            )

            self.show((self.pixels, self.preview), stage)

    def press(self, event):
        if self.selecting and not self.busy:

            x, y, width, height = self.bounds

            if (
                x <= event.x < x + width
                and y <= event.y < y + height
            ):
                self.start = (event.x, event.y)

    def endpoint(self, event):

        x, y, width, height = self.bounds

        return (
            min(max(x, event.x), x + width),
            min(max(y, event.y), y + height),
        )

    def motion(self, event):
        if self.start:
            self.canvas.delete("roi")

            self.canvas.create_rectangle(
                *self.start,
                *self.endpoint(event),
                outline=ACCENT,
                width=2,
                dash=(5, 3),
                tags="roi",
            )

    def release(self, event):
        if self.start is None:
            return
        a, b = self.start
        c, d = self.endpoint(event)
        self.start = None
        if a == c or b == d:
            return

        x, y, width, height = self.bounds
        image_height, image_width = self.pixels.shape[:2]

        left = (min(a, c) - x) * image_width // width
        top = (min(b, d) - y) * image_height // height

        right = math.ceil(
            (max(a, c) - x) * image_width / width
        )

        bottom = math.ceil(
            (max(b, d) - y) * image_height / height
        )

        roi = (
            left,
            top,
            right - left,
            bottom - top,
        )

        if self.selecting == "crop":

            self.work(
                "Cropping…",
                lambda: self.process(
                    prepare_scan(self.pixels, crop=roi).image
                ),
                lambda result: self.show(result, "Prepare scan"),
            )

        else:
            self.invert(roi)

    def invert(self, roi=None):

        def run():

            params = estimate_parameters(
                self.pixels,
                base_roi=roi,
                dmin=self.film_base if roi is None else None,
            )

            return self.process(
                invert_negative(self.pixels, params)
            )

        self.work(
            "Inverting negative…",
            run,
            lambda result: self.show(result, "Color correction"),
        )
    def correct(self):

        self.work(
            "Correcting colors…",
            lambda: self.process(
                correct_color_exposure(self.pixels, tone="print")
            ),
            lambda result: self.show(
                result,
                "Remove scratches and dust?",
            ),
        )

    def restore(self):

        self.work(
            "Removing dust and scratches…",
            lambda: self.process(
                restore_image(self.pixels).image
            ),
            self.restored,
        )

    def restored(self, result):
        self.show(result, "Export")
        self.root.after_idle(self.refine)

    def skip_restoration(self):
        self.stage = "Export"
        self.refine()

    def refine(self):
        def open_dialog(data):
            RefineDialog(
                self.root,
                data,
                self.apply_refinement,
            )

        self.work(
            "Finding neutral reference areas…",
            lambda: suggest_regions(self.pixels),
            open_dialog,
        )

    def apply_refinement(self, adjustment):

        self.work(
            "Applying color refinement…",
            lambda: self.process(adjustment(self.pixels)),
            lambda result: self.show(result, "Export"),
        )

    def save(self):

        if self.input is None or self.pixels is None:
            return

        name = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save final image",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
            initialfile=self.input.stem + "_positive.png",
        )

        if not name:
            return
        path = Path(name)

        if (
            path.suffix.lower() != ".png"
            or path.resolve() == self.input.resolve()
            or (
                path.exists()
                and path.samefile(self.input)
            )
        ):

            messagebox.showerror(
                "Save PNG",
                "Choose a PNG path different from the input scan.",
                parent=self.root,
            )

            return

        def saved(_):

            self.name.config(
                text="Saved: " + str(path)
            )

            self.stage = "Export"

        self.work(
            "Saving final image…",
            lambda: save_rgb(path, self.pixels),
            saved,
        )

    def close(self):

        self.pool.shutdown(
            wait=False,
            cancel_futures=True,
        )

        self.root.destroy()


def main():
    root = tk.Tk()
    Editor(root)
    root.mainloop()

if __name__ == "__main__":
    main()
