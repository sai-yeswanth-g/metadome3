import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk


def preprocess_image(input_image: np.ndarray, single_channel = False, win_name = None) -> np.ndarray:
    """Opens a Tkinter GUI to interactively apply image processing operations.

    Returns the final processed image upon closing or saving.
    """
    # Create copy to prevent mutating original array
    original = input_image.copy()
    processed = original.copy()
    title = win_name or "Interactive Image Preprocessor"
    # --- GUI Setup ---
    root = tk.Tk()
    root.title(title)
    root.geometry("1000x600")

    # Layout Frames
    control_frame = ttk.Frame(root, padding=10)
    control_frame.pack(side=tk.LEFT, fill=tk.Y)

    display_frame = ttk.Frame(root, padding=10)
    display_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)

    image_label = ttk.Label(display_frame)
    image_label.pack(expand=True)

    # --- State Variables ---
    grayscale_var = tk.BooleanVar(value=False)
    invert_var = tk.BooleanVar(value=False)
    brightness_var = tk.IntVar(value=0)
    contrast_var = tk.DoubleVar(value=1.0)
    blur_var = tk.IntVar(value=0)
    threshold_var = tk.IntVar(value=0)

    # --- Processing Engine ---
    def apply_pipeline(*args):
        nonlocal processed
        img = original.copy()

        # 1. Brightness & Contrast
        alpha = contrast_var.get()
        beta = brightness_var.get()
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # 2. Gaussian Blur (kernel size must be odd)
        ksize = blur_var.get()
        if ksize > 0:
            if ksize % 2 == 0:
                ksize += 1
            img = cv2.GaussianBlur(img, (ksize, ksize), 0)

        # 3. Grayscale
        if grayscale_var.get() or threshold_var.get() > 0:
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 4. Binary Thresholding
        thresh_val = threshold_var.get()
        if thresh_val > 0:
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, img = cv2.threshold(img, thresh_val, 255, cv2.THRESH_BINARY)

        # 5. Invert Colors
        if invert_var.get():
            img = cv2.bitwise_not(img)

        processed = img.copy()
        update_display(img)

    def update_display(img):
        # Convert BGR (OpenCV) to RGB (PIL/Tkinter)
        if len(img.shape) == 2:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize for display performance
        h, w, _ = rgb_img.shape
        max_dim = 600
        scale = min(max_dim / h, max_dim / w)
        if scale < 1.0:
            rgb_img = cv2.resize(
                rgb_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
            )

        pil_img = Image.fromarray(rgb_img)
        img_tk = ImageTk.PhotoImage(image=pil_img)
        image_label.config(image=img_tk)
        image_label.image = img_tk  # Keep reference to avoid garbage collection

    # --- Controls UI ---
    ttk.Label(control_frame, text="Operations", font=("Arial", 12, "bold")).pack(
        anchor="w", pady=5
    )

    # Toggles
    ttk.Checkbutton(
        control_frame,
        text="Grayscale",
        variable=grayscale_var,
        command=apply_pipeline,
    ).pack(anchor="w", pady=2)
    ttk.Checkbutton(
        control_frame, text="Invert Colors", variable=invert_var, command=apply_pipeline
    ).pack(anchor="w", pady=2)

    # Sliders
    ttk.Label(control_frame, text="Brightness").pack(anchor="w", pady=(10, 0))
    b_slider = ttk.Scale(
        control_frame,
        from_=-100,
        to=100,
        variable=brightness_var,
        command=apply_pipeline,
    )
    b_slider.pack(fill=tk.X)

    ttk.Label(control_frame, text="Contrast").pack(anchor="w", pady=(10, 0))
    c_slider = ttk.Scale(
        control_frame,
        from_=0.2,
        to=3.0,
        variable=contrast_var,
        command=apply_pipeline,
    )
    c_slider.pack(fill=tk.X)

    ttk.Label(control_frame, text="Gaussian Blur").pack(anchor="w", pady=(10, 0))
    blur_slider = ttk.Scale(
        control_frame, from_=0, to=15, variable=blur_var, command=apply_pipeline
    )
    blur_slider.pack(fill=tk.X)

    ttk.Label(control_frame, text="Binary Threshold").pack(anchor="w", pady=(10, 0))
    thresh_slider = ttk.Scale(
        control_frame,
        from_=0,
        to=255,
        variable=threshold_var,
        command=apply_pipeline,
    )
    thresh_slider.pack(fill=tk.X)

    # Done Button
    ttk.Button(control_frame, text="Apply & Close", command=root.destroy).pack(
        pady=20, fill=tk.X
    )

    # Initialize display
    apply_pipeline()

    # Block execution until window closes
    root.mainloop()

    if single_channel : 
        return processed
    
    if len(processed.shape) == 2:
        processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

    return processed


# --- Example Usage ---
if __name__ == "__main__":
    # Create a dummy test image if you don't have one loaded
    dummy_img = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.putText(
        dummy_img,
        "Test Sample",
        (50, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
    )

    # Run the interactive module
    output = preprocess_image(dummy_img)
    print(f"Returned Image Shape: {output.shape}")