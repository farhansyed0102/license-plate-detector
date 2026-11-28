import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from .detector import detect_license_plates, load_image, save_image


class LicensePlateApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.current_image: Optional[np.ndarray] = None
        self.annotated_image: Optional[np.ndarray] = None
        self.current_path: Optional[Path] = None
        self.preview_photo = None
        self.sample_path = Path(__file__).resolve().parent.parent / "samples" / "car.jpg"

        self.status_var = tk.StringVar(value="Open an image or load the sample to begin.")
        self.count_var = tk.StringVar(value="No image loaded")

        self._configure_window()
        self._build_layout()

    def _configure_window(self) -> None:
        self.root.title("License Plate Detector")
        self.root.geometry("1000x780")
        self.root.minsize(800, 650)

        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 24, "bold"))
        style.configure("TButton", padding=8)

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=20)
        container.grid(sticky="nsew")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(3, weight=1)

        ttk.Label(container, text="License Plate Detector", style="Title.TLabel").grid(
            row=0, column=0, pady=(0, 8)
        )
        ttk.Label(
            container,
            text="Highlight likely license-plate regions using classical computer vision.",
        ).grid(row=1, column=0, pady=(0, 14))

        controls = ttk.Frame(container)
        controls.grid(row=2, column=0, pady=(0, 14))
        ttk.Button(controls, text="Open Image", command=self.open_image).grid(
            row=0, column=0, padx=4
        )
        ttk.Button(controls, text="Load Sample", command=self.load_sample).grid(
            row=0, column=1, padx=4
        )
        ttk.Button(controls, text="Detect Plates", command=self.detect_plates).grid(
            row=0, column=2, padx=4
        )
        self.save_button = ttk.Button(controls, text="Save Result", command=self.save_result)
        self.save_button.grid(row=0, column=3, padx=4)
        self.save_button.configure(state="disabled")

        preview_frame = ttk.LabelFrame(container, text="Image preview", padding=8)
        preview_frame.grid(row=3, column=0, sticky="nsew")
        preview_frame.rowconfigure(0, weight=1)
        preview_frame.columnconfigure(0, weight=1)
        self.preview = tk.Label(
            preview_frame,
            text="No image loaded",
            background="#202124",
            foreground="white",
        )
        self.preview.grid(row=0, column=0, sticky="nsew")

        ttk.Label(container, textvariable=self.count_var, font=("Segoe UI", 11, "bold")).grid(
            row=4, column=0, pady=(12, 4)
        )
        ttk.Label(container, textvariable=self.status_var, wraplength=900, justify="center").grid(
            row=5, column=0, pady=(0, 4)
        )
        ttk.Label(
            container,
            text="Detection highlights candidate regions only; it does not read plate characters.",
        ).grid(row=6, column=0)

    def _display_image(self, image: np.ndarray) -> None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        preview_image = Image.fromarray(rgb)
        preview_image.thumbnail((900, 500), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(preview_image)
        self.preview.configure(image=self.preview_photo, text="")

    def _load_path(self, image_path: Path) -> None:
        try:
            image = load_image(image_path)
        except ValueError as error:
            messagebox.showerror("Image error", str(error), parent=self.root)
            return
        self.current_image = image
        self.current_path = image_path
        self.annotated_image = None
        self._display_image(image)
        self.count_var.set(f"{image.shape[1]} × {image.shape[0]} pixels")
        self.status_var.set(f"Loaded {image_path.name}")
        self.save_button.configure(state="disabled")

    def open_image(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="Select a vehicle image",
            filetypes=(
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ),
        )
        if selected:
            self._load_path(Path(selected))

    def load_sample(self) -> None:
        self._load_path(self.sample_path)

    def detect_plates(self) -> None:
        if self.current_image is None:
            self.status_var.set("Open an image before running detection.")
            return
        try:
            result = detect_license_plates(self.current_image)
        except ValueError as error:
            messagebox.showerror("Detection error", str(error), parent=self.root)
            return
        self.annotated_image = result.annotated_image
        self._display_image(self.annotated_image)
        self.count_var.set(f"{len(result.regions)} likely plate region(s) found")
        self.status_var.set("Detection complete. Review the highlighted regions before saving.")
        self.save_button.configure(state="normal")

    def save_result(self) -> None:
        if self.annotated_image is None:
            self.status_var.set("Run detection before saving a result.")
            return
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save annotated image",
            defaultextension=".png",
            initialfile="detected_plates.png",
            filetypes=(("PNG image", "*.png"), ("JPEG image", "*.jpg *.jpeg")),
        )
        if not selected:
            return
        try:
            save_image(selected, self.annotated_image)
        except (OSError, ValueError) as error:
            messagebox.showerror("Save error", str(error), parent=self.root)
            return
        self.status_var.set(f"Annotated image saved to {selected}")


def run_app() -> None:
    root = tk.Tk()
    LicensePlateApp(root)
    root.mainloop()
