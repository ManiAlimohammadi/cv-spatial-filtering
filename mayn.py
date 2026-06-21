import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps, ImageEnhance
import os
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class ImageViewerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("نمایشگر تصویر پیشرفته")
        self.root.geometry("900x700")

        self.image_path = None
        self.image = None
        self.original_image = None
        self.gray_image = None
        self.tk_image = None

        # --- Canvas ---
        self.canvas = tk.Canvas(root, bg="#444", relief=tk.SUNKEN, borderwidth=2)
        self.canvas.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        # --- کنترل‌ها (بهتر و مرتب‌تر) ---
        self.control_frame = tk.Frame(root)
        self.control_frame.pack(pady=5)

        btn_w = 15
        self.load_btn = tk.Button(self.control_frame, text="خواندن تصویر", width=btn_w, command=self.read_image)
        self.show_btn = tk.Button(self.control_frame, text="نمایش تصویر", width=btn_w, command=self.show_image)
        self.reset_btn = tk.Button(self.control_frame, text="بازگشت به رنگی", width=btn_w, command=self.show_color)
        self.info_btn = tk.Button(self.control_frame, text="اطلاعات تصویر", width=btn_w, command=self.show_info)

        self.channels_btn = tk.Button(self.control_frame, text="کانال‌های RGB", width=btn_w, command=self.show_channels)
        self.gray_btn = tk.Button(self.control_frame, text="تبدیل به خاکستری", width=btn_w, command=self.show_gray)
        self.hist_btn = tk.Button(self.control_frame, text="هیستوگرام خاکستری", width=btn_w, command=self.show_histogram)

        self.load_btn.grid(row=0, column=0, padx=4, pady=4)
        self.show_btn.grid(row=0, column=1, padx=4, pady=4)
        self.reset_btn.grid(row=0, column=2, padx=4, pady=4)
        self.info_btn.grid(row=0, column=3, padx=4, pady=4)

        self.channels_btn.grid(row=1, column=0, padx=4, pady=4)
        self.gray_btn.grid(row=1, column=1, padx=4, pady=4)
        self.hist_btn.grid(row=1, column=2, padx=4, pady=4)

        # --- روشنایی خاکستری ---
        self.brightness_frame = tk.LabelFrame(root, text="تنظیم روشنایی تصویر خاکستری", padx=10, pady=5)
        self.brightness_frame.pack(pady=5)

        tk.Label(self.brightness_frame, text="Brightness").grid(row=0, column=0, padx=5)
        self.brightness_scale = tk.Scale(self.brightness_frame, from_=0.2, to=2.0,
                                         resolution=0.1, orient=tk.HORIZONTAL, length=250)
        self.brightness_scale.set(1.0)
        self.brightness_scale.grid(row=0, column=1, padx=5)

        self.apply_brightness_btn = tk.Button(self.brightness_frame, text="اعمال", width=12, command=self.adjust_brightness)
        self.apply_brightness_btn.grid(row=0, column=2, padx=5)

    # ---------- بارگذاری ----------
    def read_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )
        if file_path:
            self.image_path = file_path
            self.image = Image.open(file_path)
            self.original_image = self.image.copy()
            self.gray_image = None
            messagebox.showinfo("موفقیت", "تصویر بارگذاری شد.")
            self.show_image()

    # ---------- نمایش ----------
    def show_image(self, img=None):
        if img is None:
            if not self.image:
                messagebox.showwarning("خطا", "ابتدا یک تصویر را بخوانید.")
                return
            img = self.image

        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        if canvas_width < 2 or canvas_height < 2:
            return

        img_copy = img.copy()
        img_copy.thumbnail((canvas_width, canvas_height), Image.Resampling.LANCZOS)

        self.tk_image = ImageTk.PhotoImage(img_copy)
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2,
                                 image=self.tk_image, anchor=tk.CENTER)

    # ---------- بازگشت به رنگی ----------
    def show_color(self):
        if self.original_image:
            self.image = self.original_image.copy()
            self.show_image(self.image)

    # ---------- اطلاعات تصویر ----------
    def show_info(self):
        if not self.image:
            messagebox.showwarning("خطا", "تصویری بارگذاری نشده است.")
            return

        file_size = os.path.getsize(self.image_path)
        size_kb = file_size / 1024
        size_mb = size_kb / 1024

        width, height = self.image.size
        total_pixels = width * height

        mode = self.image.mode
        if mode in ("L", "LA", "1"):
            color_type = "خاکستری"
        else:
            color_type = "رنگی"

        info_text = (
            f"مسیر فایل:\n{self.image_path}\n\n"
            f"اندازه فایل: {file_size} بایت (≈ {size_kb:.2f} KB / {size_mb:.2f} MB)\n"
            f"نوع تصویر: {color_type}\n"
            f"مود تصویر: {mode}\n"
            f"ابعاد: {width} × {height}\n"
            f"تعداد کل پیکسل‌ها: {total_pixels}"
        )
        messagebox.showinfo("اطلاعات تصویر", info_text)

    # ---------- نمایش کانال‌های RGB درست ----------
    def show_channels(self):
        if not self.image:
            messagebox.showwarning("خطا", "ابتدا یک تصویر را بخوانید.")
            return

        # اگر تصویر RGB نیست به RGB تبدیل می‌کنیم
        rgb_img = self.image.convert("RGB")
        r, g, b = rgb_img.split()

        # صفر برای رنگ‌های خالی
        zero = Image.new("L", rgb_img.size, 0)

        # کانال‌های رنگی واقعی
        r_img = Image.merge("RGB", (r, zero, zero))
        g_img = Image.merge("RGB", (zero, g, zero))
        b_img = Image.merge("RGB", (zero, zero, b))

        win = tk.Toplevel(self.root)
        win.title("کانال‌های RGB")
        win.geometry("700x260")

        images = [("Red", r_img), ("Green", g_img), ("Blue", b_img)]
        win._img_refs = []  # جلوگیری از GC

        for i, (title, img) in enumerate(images):
            frame = tk.Frame(win, padx=10, pady=10)
            frame.grid(row=0, column=i, sticky="n")

            tk.Label(frame, text=title, font=("Arial", 12, "bold")).pack()
            canvas = tk.Canvas(frame, width=200, height=200, bg="black")
            canvas.pack()

            img_copy = img.copy()
            img_copy.thumbnail((200, 200))
            tk_img = ImageTk.PhotoImage(img_copy)
            win._img_refs.append(tk_img)

            canvas.create_image(100, 100, image=tk_img)

    # ---------- تبدیل به خاکستری ----------
    def show_gray(self):
        if not self.image:
            messagebox.showwarning("خطا", "ابتدا یک تصویر را بخوانید.")
            return

        self.gray_image = ImageOps.grayscale(self.image)
        self.show_image(self.gray_image)

    # ---------- هیستوگرام انگلیسی ----------
    def show_histogram(self):
        if not self.image:
            messagebox.showwarning("خطا", "ابتدا یک تصویر را بخوانید.")
            return

        gray = ImageOps.grayscale(self.image)
        hist = gray.histogram()

        # سه مقدار بیشترین فراوانی
        top3 = sorted(range(256), key=lambda i: hist[i], reverse=True)[:3]

        # پنجره نمودار
        win = tk.Toplevel(self.root)
        win.title("Grayscale Histogram")
        win.geometry("720x520")

        # ساخت Figure مستقل برای جلوگیری از مشکل «سه تکه شدن»
        fig = Figure(figsize=(7, 4), dpi=100)
        ax = fig.add_subplot(111)

        ax.bar(range(256), hist, color='gray', edgecolor='black', linewidth=0.2)
        ax.set_title("Grayscale Histogram", fontsize=12)
        ax.set_xlabel("Intensity Level", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_xlim(0, 255)

        # تیک‌ها مرتب و خوانا
        ax.set_xticks(range(0, 256, 32))
        ax.tick_params(axis='both', labelsize=9)

        # فاصله مناسب برای جلوگیری از چسبیدن به سقف
        fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.15)

        # علامت‌گذاری سه سطح بیشترین فراوانی
        for v in top3:
            ax.axvline(v, color='red', linestyle='--', linewidth=1)

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(pady=10)

        info = tk.Label(win, text=f"Top 3 intensity levels: {top3[0]}, {top3[1]}, {top3[2]}")
        info.pack(pady=5)

    # ---------- تنظیم روشنایی خاکستری ----------
    def adjust_brightness(self):
        if not self.image:
            messagebox.showwarning("خطا", "ابتدا یک تصویر را بخوانید.")
            return

        if self.gray_image is None:
            self.gray_image = ImageOps.grayscale(self.image)

        factor = self.brightness_scale.get()
        enhancer = ImageEnhance.Brightness(self.gray_image)
        adjusted = enhancer.enhance(factor)
        self.show_image(adjusted)


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageViewerApp(root)
    root.mainloop()

