"""Select a neutral reference from detected outlines or a freehand region."""
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from refinement import neutral_adjustment


class RefineDialog:
    def __init__(self, parent, data, commit):
        self.sample, self.labels = data
        self.commit = commit
        self.hover = self.points = None
        self.win = tk.Toplevel(parent, bg="#171717")
        self.win.title("Select neutral reference")
        self.win.transient(parent)
        self.win.grab_set()
        self.win.bind("<Escape>", lambda _: self.win.destroy())
        h, w = self.labels.shape
        self.canvas = tk.Canvas(self.win, width=w, height=h, bg="#101010",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(padx=12, pady=12)
        self.canvas.bind("<Motion>", self.point)
        self.canvas.bind("<Leave>", self.leave)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.message = tk.StringVar(value="Click a gray or white area, or drag around it, to balance the photo.")
        tk.Label(self.win, textvariable=self.message, fg="white", bg="#171717").pack()
        ttk.Button(self.win, text="Skip", command=self.win.destroy).pack(pady=(0, 10))
        self.draw()

    def draw(self):
        img = self.sample.copy()
        if self.hover is not None:
            contours, _ = cv2.findContours(self.hover, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (0, 0, 0), 3)
            cv2.drawContours(img, contours, -1, (255, 255, 255), 1)
        self.photo = ImageTk.PhotoImage(Image.fromarray(img))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")

    def leave(self, _):
        self.hover = None
        self.draw()

    def point(self, event):
        h, w = self.labels.shape
        if 0 <= event.x < w and 0 <= event.y < h:
            label = self.labels[event.y, event.x]
            self.hover = (self.labels == label).astype(np.uint8)
            self.draw()

    def press(self, event):
        self.point(event)
        self.points = [(event.x, event.y)]

    def drag(self, event):
        if self.points:
            self.canvas.create_line(*self.points[-1], event.x, event.y, fill="white", width=2)
            self.points.append((event.x, event.y))

    def release(self, event):
        if not self.points:
            return
        polygon = np.asarray(self.points + [(event.x, event.y)], dtype=np.int32)
        if cv2.contourArea(polygon) >= 9:
            mask = np.zeros(self.labels.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 1)
        else:
            x, y = self.points[0]
            mask = self.labels == self.labels[y, x]
        self.points = None
        try:
            adjustment = neutral_adjustment(self.sample, mask)
        except ValueError as error:
            self.message.set(str(error))
            self.draw()
            return
        self.win.destroy()
        self.commit(adjustment)
