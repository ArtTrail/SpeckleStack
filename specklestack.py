#!/usr/bin/env python3
"""
SpeckleStack GUI -- FITS Speckle Image Stacker
============================================
A graphical front-end for stack_fits.py.

* Browse to a folder of FITS frames (speckle / single-star data)
* Configure stacking options (method, alignment, sigma-clip)
* Stack with live progress log
* Preview the result with draggable black/white level controls
* Save the stacked FITS to a chosen output folder

Requirements:
    pip install astropy numpy scipy scikit-image Pillow matplotlib
"""

import sys
import subprocess
import threading
import warnings
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# -- Auto-install missing packages --------------------------------------------
_REQUIRED = [
    ("astropy",    "astropy"),
    ("numpy",      "numpy"),
    ("scipy",      "scipy"),
    ("skimage",    "scikit-image"),
    ("PIL",        "Pillow"),
    ("matplotlib", "matplotlib"),
]

def _pip_install(pkg_name, import_name):
    """Install pkg_name via pip; return True on success."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", pkg_name],
            capture_output=True, text=True
        )
        return result.returncode == 0
    except Exception:
        return False

def _check_and_install():
    """Check for missing packages and pip-install them synchronously in the main thread."""
    missing = []
    for import_name, pkg_name in _REQUIRED:
        try:
            __import__(import_name)
        except ImportError:
            missing.append((import_name, pkg_name))

    if not missing:
        return True

    # Build a simple progress window driven by update() -- no threads needed
    win = tk.Toplevel()
    win.title("SpeckleStack -- Installing Dependencies")
    win.geometry("480x210")
    win.configure(bg="#1e1e2e")
    win.resizable(False, False)
    win.grab_set()

    tk.Label(win, text="Installing required packages...",
             bg="#1e1e2e", fg="#d8d8f0",
             font=("Segoe UI", 13, "bold")).pack(pady=(24, 6))
    lbl = tk.Label(win, text="", bg="#1e1e2e", fg="#4a9eff",
                   font=("Segoe UI", 11))
    lbl.pack()
    bar = ttk.Progressbar(win, mode="indeterminate", length=380)
    bar.pack(pady=16)
    bar.start(10)
    win.update()

    failed = []
    for import_name, pkg_name in missing:
        lbl.configure(text=f"pip install {pkg_name}")
        win.update()
        if not _pip_install(pkg_name, import_name):
            failed.append(pkg_name)
        win.update()

    bar.stop()
    win.destroy()

    if failed:
        messagebox.showerror(
            "Install Failed",
            f"Could not install:\n  {', '.join(failed)}\n\n"
            f"Try manually:\n  pip install {' '.join(failed)}"
        )
        return False
    return True

# Run before importing scientific libs
_root_check = tk.Tk()
_root_check.withdraw()
if not _check_and_install():
    _root_check.destroy()
    sys.exit(1)

# -- Import scientific libraries (now guaranteed present) ----------------------
import numpy as np  # noqa: E402

try:
    from astropy.io import fits
    from astropy.visualization import ZScaleInterval, PercentileInterval
except ImportError:
    messagebox.showerror("Import Error", "astropy could not be imported after install.")
    sys.exit(1)

try:
    from PIL import Image, ImageTk
except ImportError:
    messagebox.showerror("Import Error", "Pillow could not be imported after install.")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
except ImportError:
    messagebox.showerror("Import Error", "matplotlib could not be imported after install.")
    sys.exit(1)

_root_check.destroy()

# -- Import stacking logic from stack_fits.py ---------------------------------
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
try:
    from stack_fits import load_fits_image, align_images, stack_images, build_output_header
except ImportError as e:
    _r = tk.Tk(); _r.withdraw()
    messagebox.showerror("Import Error",
                         f"Could not import stack_fits.py:\n{e}\n\n"
                         "Make sure stack_fits.py is in the same folder.")
    sys.exit(1)

# -- Colour palette (matches Simple FITS Viewer) -------------------------------
NAV_COLOR   = "#1b3f6b"
NAV_FG      = "#ffffff"
BG_COLOR    = "#1e1e2e"
FRAME_COLOR = "#252535"
TEXT_COLOR  = "#d8d8f0"
ACCENT      = "#4a9eff"
LOG_BG      = "#12121e"

APP_VERSION = "1.3.0"


# -----------------------------------------------------------------------------
class SpeckleStackGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"SpeckleStack -- FITS Speckle Stacker  v{APP_VERSION}")
        self.root.configure(bg=BG_COLOR)
        self.root.geometry("1600x812")
        self.root.minsize(1150, 700)

        # -- State -------------------------------------------------------------
        self.input_dir  = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.method     = tk.StringVar(value="median")
        self.do_align   = tk.BooleanVar(value=True)
        self.sigma_clip = tk.BooleanVar(value=False)
        self.auto_ref   = tk.BooleanVar(value=True)
        self.ref_frame  = tk.IntVar(value=0)

        self.black_level = tk.DoubleVar(value=0.0)
        self.white_level = tk.DoubleVar(value=1.0)

        self._stacked_data: np.ndarray | None = None   # raw float32
        self._data_min: float = 0.0
        self._data_max: float = 1.0
        self._tk_image = None
        self._stacking = False
        self._level_after_id = None
        self._resize_after_id = None

        # Histogram drag state
        self._hist_dragging: str | None = None
        self._black_vline = None
        self._white_vline = None

        self._build_ui()

    # =========================================================================
    # UI Construction
    # =========================================================================
    def _build_ui(self):
        self._build_menubar()
        self._build_toolbar()

        # Main horizontal split: left controls | right preview
        pw = tk.PanedWindow(self.root, orient="horizontal",
                            bg=BG_COLOR, sashwidth=6, sashpad=0,
                            sashrelief="flat", relief="flat")
        pw.pack(fill="both", expand=True)

        left = tk.Frame(pw, bg=BG_COLOR)
        pw.add(left, minsize=520, width=560)

        right = tk.Frame(pw, bg=BG_COLOR)
        pw.add(right, minsize=500)

        self._build_controls(left)
        self._build_preview(right)

    # -- Menubar ---------------------------------------------------------------
    def _build_menubar(self):
        mb_kw   = dict(bg=NAV_COLOR,    fg=NAV_FG,    tearoff=False,
                       activebackground=ACCENT, activeforeground="white")
        item_kw = dict(bg=FRAME_COLOR,  fg=TEXT_COLOR, tearoff=False,
                       activebackground=ACCENT, activeforeground="white")

        menubar = tk.Menu(self.root, **mb_kw)
        self.root.config(menu=menubar)

        hm = tk.Menu(menubar, **item_kw)
        menubar.add_cascade(label="Help", menu=hm)
        hm.add_command(label="User Guide...",       command=self._show_user_guide)
        hm.add_command(label="Revision History...", command=self._show_rev_history)
        hm.add_separator()
        hm.add_command(label="About...",            command=self._show_about)

    # -- Toolbar --------------------------------------------------------------
    def _build_toolbar(self):
        tb = tk.Frame(self.root, bg=NAV_COLOR, height=44)
        tb.pack(fill="x")
        tb.pack_propagate(False)

        def btn(text, cmd):
            return tk.Button(tb, text=text, command=cmd,
                             bg=NAV_COLOR, fg=NAV_FG, relief="flat",
                             padx=10, pady=4, font=("Segoe UI", 11),
                             cursor="hand2",
                             activebackground="#2a5faa", activeforeground="white")

        btn("Browse Input",  self._browse_input).pack(side="left", padx=4, pady=4)
        btn("Browse Output", self._browse_output).pack(side="left", padx=4, pady=4)
        ttk.Separator(tb, orient="vertical").pack(side="left", fill="y", padx=8, pady=6)
        self._stack_btn = btn(">  Stack Frames", self._start_stack)
        self._stack_btn.pack(side="left", padx=4, pady=4)
        self._stack_btn.configure(bg="#1a5080")
        ttk.Separator(tb, orient="vertical").pack(side="left", fill="y", padx=8, pady=6)
        btn("Save FITS...", self._save_fits).pack(side="left", padx=4, pady=4)
        btn("Auto Stretch", self._auto_stretch).pack(side="right", padx=4, pady=4)

        self._status_lbl = tk.Label(tb, text="Ready", bg=NAV_COLOR, fg=NAV_FG,
                                    font=("Segoe UI", 11), anchor="w")
        self._status_lbl.pack(side="left", padx=12)

    # -- Left panel: controls + log --------------------------------------------
    def _build_controls(self, parent):
        # -- Folder paths -----------------------------------------------------
        sec = self._section(parent, "Folders")

        self._path_row(sec, "Input folder:",  self.input_dir,  self._browse_input)
        self._path_row(sec, "Output folder:", self.output_dir, self._browse_output)

        # -- Stacking options -------------------------------------------------
        sec2 = self._section(parent, "Stacking Options")
        opt_kw = dict(bg=FRAME_COLOR, fg=TEXT_COLOR, font=("Segoe UI", 12))
        pad = dict(anchor="w", padx=12, pady=3)

        # Method
        row = tk.Frame(sec2, bg=FRAME_COLOR)
        row.pack(fill="x", **pad)
        tk.Label(row, text="Combine method:", **opt_kw).pack(side="left")
        for m in ("median", "mean", "sum"):
            tk.Radiobutton(row, text=m, variable=self.method, value=m,
                           bg=FRAME_COLOR, fg=TEXT_COLOR, selectcolor="#1b3f6b",
                           activebackground=FRAME_COLOR, activeforeground=TEXT_COLOR,
                           font=("Segoe UI", 12)).pack(side="left", padx=6)

        tk.Checkbutton(sec2, text="Align frames",
                       variable=self.do_align,
                       bg=FRAME_COLOR, fg=TEXT_COLOR, selectcolor="#1b3f6b",
                       activebackground=FRAME_COLOR, activeforeground=TEXT_COLOR,
                       font=("Segoe UI", 12)).pack(**pad)

        tk.Label(sec2, text="  Alignment: FFT phase cross-correlation (sub-pixel)",
                 bg=FRAME_COLOR, fg="#888899",
                 font=("Segoe UI", 10, "italic")).pack(anchor="w", padx=28, pady=(0, 4))

        tk.Checkbutton(sec2, text="3-sigma clipping before combine",
                       variable=self.sigma_clip,
                       bg=FRAME_COLOR, fg=TEXT_COLOR, selectcolor="#1b3f6b",
                       activebackground=FRAME_COLOR, activeforeground=TEXT_COLOR,
                       font=("Segoe UI", 12)).pack(**pad)

        auto_row = tk.Frame(sec2, bg=FRAME_COLOR)
        auto_row.pack(fill="x", **pad)
        tk.Checkbutton(auto_row, text="Auto-select best reference frame",
                       variable=self.auto_ref,
                       command=self._toggle_auto_ref,
                       bg=FRAME_COLOR, fg=TEXT_COLOR, selectcolor="#1b3f6b",
                       activebackground=FRAME_COLOR, activeforeground=TEXT_COLOR,
                       font=("Segoe UI", 12)).pack(side="left")

        ref_row = tk.Frame(sec2, bg=FRAME_COLOR)
        ref_row.pack(fill="x", **pad)
        tk.Label(ref_row, text="  Reference frame index:", **opt_kw).pack(side="left")
        self._ref_spinbox = tk.Spinbox(ref_row, textvariable=self.ref_frame,
                                       from_=0, to=9999, width=6,
                                       bg="#1a1a2e", fg=TEXT_COLOR,
                                       insertbackground=TEXT_COLOR,
                                       disabledbackground="#1a1a2e",
                                       disabledforeground="#555566",
                                       font=("Segoe UI", 12), state="disabled")
        self._ref_spinbox.pack(side="left", padx=6)

        # -- Stack button (big) ------------------------------------------------
        tk.Button(parent, text=">  STACK FRAMES", command=self._start_stack,
                  bg="#1a5080", fg="white", relief="flat",
                  font=("Segoe UI", 14, "bold"), cursor="hand2",
                  pady=10).pack(fill="x", padx=12, pady=(10, 4))

        # -- Progress bar ------------------------------------------------------
        self._progress = ttk.Progressbar(parent, mode="indeterminate")
        self._progress.pack(fill="x", padx=12, pady=(0, 8))

        # -- Activity log ------------------------------------------------------
        log_sec = self._section(parent, "Activity Log", expand=True)
        self._log = tk.Text(log_sec, bg=LOG_BG, fg=TEXT_COLOR,
                            font=("Consolas", 11), relief="flat",
                            wrap="word", state="disabled", height=16)
        sb = ttk.Scrollbar(log_sec, command=self._log.yview)
        self._log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._log.pack(fill="both", expand=True)

    def _section(self, parent, title, expand=False):
        """Labelled section frame."""
        outer = tk.Frame(parent, bg=BG_COLOR)
        outer.pack(fill="both", expand=expand, padx=8, pady=4)
        tk.Label(outer, text=title, bg=BG_COLOR, fg=ACCENT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=4)
        inner = tk.Frame(outer, bg=FRAME_COLOR, bd=1, relief="solid")
        inner.pack(fill="both", expand=expand, padx=0, pady=(2, 0))
        return inner

    def _path_row(self, parent, label, var, cmd):
        row = tk.Frame(parent, bg=FRAME_COLOR)
        row.pack(fill="x", padx=8, pady=4)
        tk.Label(row, text=label, bg=FRAME_COLOR, fg=TEXT_COLOR,
                 font=("Segoe UI", 11), width=14, anchor="w").pack(side="left")
        tk.Entry(row, textvariable=var, bg="#1a1a2e", fg=TEXT_COLOR,
                 insertbackground=TEXT_COLOR, font=("Segoe UI", 11),
                 relief="flat").pack(side="left", fill="x", expand=True, padx=4)
        tk.Button(row, text="...", command=cmd,
                  bg=NAV_COLOR, fg=NAV_FG, relief="flat", padx=6,
                  font=("Segoe UI", 11), cursor="hand2").pack(side="left")

    # -- Right panel: preview canvas + histogram + level sliders ---------------
    def _build_preview(self, parent):
        # Image canvas
        cf = tk.Frame(parent, bg="black")
        cf.pack(fill="both", expand=True)

        self._canvas = tk.Canvas(cf, bg="#0a0a0f", cursor="crosshair",
                                 highlightthickness=0)
        hsb = ttk.Scrollbar(cf, orient="horizontal", command=self._canvas.xview)
        vsb = ttk.Scrollbar(cf, orient="vertical",   command=self._canvas.yview)
        self._canvas.configure(xscrollcommand=hsb.set, yscrollcommand=vsb.set)
        hsb.pack(side="bottom", fill="x")
        vsb.pack(side="right",  fill="y")
        self._canvas.pack(fill="both", expand=True)

        self._placeholder = self._canvas.create_text(
            400, 300,
            text="Stack frames to see preview here",
            fill="#444466", font=("Segoe UI", 14), anchor="center",
            tags="placeholder"
        )

        self._canvas.bind("<MouseWheel>", self._on_mousewheel)
        self._canvas.bind("<Button-4>",   lambda e: self._zoom(1.1))
        self._canvas.bind("<Button-5>",   lambda e: self._zoom(0.9))
        self._canvas.bind("<Configure>",  self._on_canvas_resize)
        self._zoom_level = 1.0

        # Histogram + level controls
        self._build_histogram(parent)

    def _build_histogram(self, parent):
        hf = tk.Frame(parent, bg=FRAME_COLOR, height=220)
        hf.pack(fill="x")
        hf.pack_propagate(False)

        # Matplotlib histogram
        self._hist_fig = Figure(figsize=(5, 1.2), dpi=96, facecolor="#12121e")
        self._hist_ax  = self._hist_fig.add_subplot(111)
        self._hist_ax.set_facecolor("#12121e")
        self._hist_fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.20)

        self._hist_widget = FigureCanvasTkAgg(self._hist_fig, master=hf)
        self._hist_widget.get_tk_widget().pack(side="left", fill="both", expand=True)

        # Drag events on histogram
        self._hist_widget.mpl_connect("button_press_event",   self._hist_press)
        self._hist_widget.mpl_connect("motion_notify_event",  self._hist_motion)
        self._hist_widget.mpl_connect("button_release_event", self._hist_release)

        # Level controls panel
        ctrl = tk.Frame(hf, bg=FRAME_COLOR, width=290)
        ctrl.pack(side="right", fill="y", padx=8)
        ctrl.pack_propagate(False)

        lbl_kw  = dict(bg=FRAME_COLOR, fg=TEXT_COLOR, font=("Segoe UI", 12))
        sldr_kw = dict(bg=FRAME_COLOR, fg=TEXT_COLOR, troughcolor="#2a2a48",
                       highlightthickness=0, length=170, relief="flat")
        pm_kw   = dict(bg="#1a3060", fg="white", relief="flat",
                       font=("Segoe UI", 13, "bold"), cursor="hand2",
                       width=2, pady=1)

        tk.Label(ctrl, text="Black Level", **lbl_kw).pack(pady=(10, 0))
        blk_row = tk.Frame(ctrl, bg=FRAME_COLOR)
        blk_row.pack()
        tk.Button(blk_row, text="-",
                  command=lambda: self._bump("black", -0.001), **pm_kw).pack(side="left")
        self._black_slider = tk.Scale(blk_row, variable=self.black_level,
                                      from_=0.0, to=1.0, resolution=0.001,
                                      orient="horizontal", showvalue=True, digits=4,
                                      command=lambda _: self._on_level_changed(),
                                      **sldr_kw)
        self._black_slider.pack(side="left")
        tk.Button(blk_row, text="+",
                  command=lambda: self._bump("black", +0.001), **pm_kw).pack(side="left")

        tk.Label(ctrl, text="White Level", **lbl_kw).pack(pady=(8, 0))
        wht_row = tk.Frame(ctrl, bg=FRAME_COLOR)
        wht_row.pack()
        tk.Button(wht_row, text="-",
                  command=lambda: self._bump("white", -0.001), **pm_kw).pack(side="left")
        self._white_slider = tk.Scale(wht_row, variable=self.white_level,
                                      from_=0.0, to=1.0, resolution=0.001,
                                      orient="horizontal", showvalue=True, digits=4,
                                      command=lambda _: self._on_level_changed(),
                                      **sldr_kw)
        self._white_slider.pack(side="left")
        self._white_slider.set(1.0)
        tk.Button(wht_row, text="+",
                  command=lambda: self._bump("white", +0.001), **pm_kw).pack(side="left")

        tk.Button(ctrl, text="Auto Stretch", command=self._auto_stretch,
                  bg="#1a5080", fg="white", relief="flat",
                  font=("Segoe UI", 12), cursor="hand2",
                  pady=4).pack(pady=8, fill="x", padx=4)

    def _toggle_auto_ref(self):
        if self.auto_ref.get():
            self._ref_spinbox.configure(state="disabled")
        else:
            self._ref_spinbox.configure(state="normal")

    # =========================================================================
    # Browse helpers
    # =========================================================================
    def _browse_input(self):
        d = filedialog.askdirectory(title="Select input folder of FITS files")
        if d:
            self.input_dir.set(d)

    def _browse_output(self):
        d = filedialog.askdirectory(title="Select output folder for stacked FITS")
        if d:
            self.output_dir.set(d)

    # =========================================================================
    # Stacking
    # =========================================================================
    def _start_stack(self):
        if self._stacking:
            return

        in_dir = self.input_dir.get().strip()
        if not in_dir:
            messagebox.showwarning("No input folder", "Please browse to an input folder first.")
            return

        in_path = Path(in_dir)
        if not in_path.is_dir():
            messagebox.showerror("Not a folder", f"Input path does not exist:\n{in_dir}")
            return

        out_dir = self.output_dir.get().strip()
        out_path = Path(out_dir) if out_dir else in_path
        out_path.mkdir(parents=True, exist_ok=True)

        self._stacking = True
        self._stack_btn.configure(state="disabled")
        self._progress.start(10)
        self._set_status("Stacking...")
        self._log_clear()

        # Run in background thread
        t = threading.Thread(target=self._run_stack,
                             args=(in_path, out_path),
                             daemon=True)
        t.start()

    def _run_stack(self, in_path: Path, out_path: Path):
        """Worker thread: load -> align -> stack -> save -> update preview."""
        # Suppress routine astropy FITS warnings (truncation, SIMPLE card format)
        warnings.filterwarnings("ignore", category=UserWarning, module="astropy")
        warnings.filterwarnings("ignore", message=".*SIMPLE.*")
        warnings.filterwarnings("ignore", message=".*truncated.*")
        try:
            # -- gather files -----------------------------------------------
            fits_files = []
            for ext in ["*.fits", "*.fit", "*.fts", "*.FIT", "*.FITS", "*.FTS"]:
                fits_files = sorted(in_path.glob(ext))
                if fits_files:
                    break

            if not fits_files:
                self._log_append(f"ERROR: No FITS files found in:\n  {in_path}\n")
                return

            self._log_append(f"Found {len(fits_files)} FITS file(s) in:\n  {in_path}\n")

            # -- load -------------------------------------------------------
            self._log_append("Loading frames...")
            images, ref_header = [], None
            for i, f in enumerate(fits_files):
                try:
                    data, hdr = load_fits_image(f)
                    images.append(data)
                    if i == 0:
                        ref_header = hdr
                    self._log_append(f"  [{i+1:03d}/{len(fits_files)}] {f.name}  {data.shape}")
                except Exception as e:
                    self._log_append(f"  [!] Could not load {f.name}: {e}")

            if not images:
                self._log_append("ERROR: No images loaded.")
                return

            # -- select reference frame -------------------------------------
            auto_ref_used = False
            if self.do_align.get() and self.auto_ref.get():
                scores = [float(img.var() / img.mean()) if float(img.mean()) > 0 else 0.0
                          for img in images]
                ref_idx = int(np.argmax(scores))
                auto_ref_used = True
                self._log_append(f"\nAuto-selected reference frame: #{ref_idx} "
                                 f"(norm. variance score: {scores[ref_idx]:.2f})")
            else:
                ref_idx = min(self.ref_frame.get(), len(images) - 1)

            # -- align ------------------------------------------------------
            if self.do_align.get():
                self._log_append(f"Aligning {len(images)} frames to ref #{ref_idx} "
                                 f"(FFT phase cross-correlation)...")
                images, success_mask = align_images(images, reference_idx=ref_idx)
                images = [img for img, ok in zip(images, success_mask) if ok]
                n_good = sum(success_mask)
                self._log_append(f"  {n_good}/{len(success_mask)} frames aligned successfully.")
            else:
                self._log_append("\nAlignment skipped.")

            if not images:
                self._log_append("ERROR: No images remaining after alignment.")
                return

            # -- stack ------------------------------------------------------
            method = self.method.get()
            sc     = self.sigma_clip.get()
            self._log_append(f"\nStacking {len(images)} frames ({method}"
                             f"{', sigma-clip' if sc else ''})...")
            stacked = stack_images(images, method=method, sigma_clip=sc)
            self._log_append(f"  Shape: {stacked.shape}  "
                             f"Min={stacked.min():.1f}  Max={stacked.max():.1f}  "
                             f"Mean={stacked.mean():.1f}")

            # -- build filename stem ----------------------------------------
            import datetime as _dt
            obj_name  = ref_header.get("OBJECT", "TARGET").replace(" ", "_").replace("+", "p")
            date_obs  = ref_header.get("DATE-OBS", "")[:10].replace("-", "")
            al_short  = "xcorr" if self.do_align.get() else "noalign"
            sc_tag    = "_sc" if sc else ""
            filt_tag  = ref_header.get("FILTER", "").strip().replace(" ", "")
            filt_tag  = f"_{filt_tag}" if filt_tag else ""
            run_ts    = _dt.datetime.now().strftime("%H%M%S")
            base_stem = f"{obj_name}_{date_obs}{filt_tag}_{method}_{al_short}{sc_tag}_stack_{len(images)}fr"
            # Avoid overwriting: append _HHMMSSand increment if still collides
            stem = base_stem + f"_{run_ts}"
            fits_path = out_path / (stem + ".fits")
            counter = 1
            while fits_path.exists():
                stem = base_stem + f"_{run_ts}_{counter}"
                fits_path = out_path / (stem + ".fits")
                counter += 1

            # -- save FITS --------------------------------------------------
            out_fits = fits_path
            out_hdr  = build_output_header(ref_header, len(images), method, sc)
            out_hdr["ALIGNMTH"] = (al_short, "Alignment method used")
            hdu = fits.PrimaryHDU(data=stacked, header=out_hdr)
            hdu.writeto(out_fits, overwrite=True)
            self._log_append(f"\nSaved: {out_fits}")

            # -- compute image stats for report -----------------------------
            flat    = stacked.ravel()
            corners = np.concatenate([
                stacked[:50, :50].ravel(), stacked[:50, -50:].ravel(),
                stacked[-50:, :50].ravel(), stacked[-50:, -50:].ravel()
            ])
            bg_mean  = float(np.median(corners))
            bg_std   = float(corners.std())
            peak_val = float(stacked.max())
            peak_pos = np.unravel_index(np.argmax(stacked), stacked.shape)
            snr      = (peak_val - bg_mean) / bg_std if bg_std > 0 else 0.0

            # rough FWHM via half-power radius
            half_max = bg_mean + (peak_val - bg_mean) / 2.0
            cy, cx   = peak_pos
            Y, X     = np.ogrid[:stacked.shape[0], :stacked.shape[1]]
            R        = np.sqrt((X - cx)**2 + (Y - cy)**2)
            radii    = np.arange(0, min(stacked.shape) // 2)
            fwhm_px  = None
            for rad in radii:
                ring = (R >= rad) & (R < rad + 1)
                if ring.any() and stacked[ring].mean() < half_max:
                    fwhm_px = rad * 2
                    break

            # -- write companion .txt report --------------------------------
            out_txt = out_path / (stem + "_report.txt")
            exptime = ref_header.get("EXPTIME", "N/A")
            instrume = ref_header.get("INSTRUME", "N/A")
            telescop = ref_header.get("TELESCOP", "N/A")
            with open(out_txt, "w") as f:
                f.write(f"SpeckleStack Stack Report\n")
                f.write(f"{'='*50}\n\n")
                f.write(f"Object         : {ref_header.get('OBJECT', 'N/A')}\n")
                f.write(f"Date-Obs       : {ref_header.get('DATE-OBS', 'N/A')}\n")
                f.write(f"Telescope      : {telescop}\n")
                f.write(f"Instrument     : {instrume}\n")
                f.write(f"Filter         : {ref_header.get('FILTER', 'N/A')}\n")
                f.write(f"Exp time/frame : {exptime} s\n")
                f.write(f"\nStack Parameters\n{'-'*30}\n")
                f.write(f"Frames stacked : {len(images)}\n")
                f.write(f"Combine method : {method}\n")
                f.write(f"Alignment      : {'xcorr' if self.do_align.get() else 'none'}\n")
                f.write(f"Sigma clipping : {'Yes' if sc else 'No'}\n")
                ref_mode = "auto (normalized variance)" if auto_ref_used else "manual"
                f.write(f"Reference frame: {ref_idx} ({ref_mode})\n")
                f.write(f"Image size     : {stacked.shape[1]} x {stacked.shape[0]} px\n")
                f.write(f"\nImage Statistics\n{'-'*30}\n")
                f.write(f"Min            : {stacked.min():.2f} ADU\n")
                f.write(f"Max            : {stacked.max():.2f} ADU\n")
                f.write(f"Mean           : {stacked.mean():.2f} ADU\n")
                f.write(f"Median         : {float(np.median(stacked)):.2f} ADU\n")
                f.write(f"Std dev        : {stacked.std():.2f} ADU\n")
                f.write(f"\nBackground (corner regions)\n{'-'*30}\n")
                f.write(f"BG mean        : {bg_mean:.2f} ADU\n")
                f.write(f"BG std dev     : {bg_std:.2f} ADU\n")
                f.write(f"\nStar / Peak\n{'-'*30}\n")
                f.write(f"Peak value     : {peak_val:.2f} ADU\n")
                f.write(f"Peak position  : x={cx}, y={cy} px\n")
                f.write(f"Peak - BG      : {peak_val - bg_mean:.2f} ADU\n")
                f.write(f"SNR (peak/BG)  : {snr:.1f}\n")
                if fwhm_px is not None:
                    f.write(f"Est. FWHM      : ~{fwhm_px} px\n")
                f.write(f"\nPercentiles\n{'-'*30}\n")
                for pct in (1, 5, 25, 50, 75, 95, 99):
                    f.write(f"  p{pct:<3d}         : {np.percentile(stacked, pct):.2f} ADU\n")
                f.write(f"\nOutput Files\n{'-'*30}\n")
                f.write(f"FITS           : {out_fits.name}\n")
                f.write(f"Report         : {out_txt.name}\n")

            self._log_append(f"Report : {out_txt}\n")
            self._set_status(f"Done -- {out_fits.name}")

            # -- update preview ---------------------------------------------
            self._stacked_data = stacked
            self.root.after(0, self._init_preview)

        except Exception as e:
            import traceback
            self._log_append(f"\nERROR: {e}\n{traceback.format_exc()}")
            self._set_status("Error -- see log")
        finally:
            self._stacking = False
            self.root.after(0, self._stack_done)

    def _stack_done(self):
        self._progress.stop()
        self._stack_btn.configure(state="normal")

    # =========================================================================
    # Preview & Level Controls
    # =========================================================================
    def _init_preview(self):
        """Called after stacking: compute data range, auto-stretch, draw."""
        d = self._stacked_data
        self._data_min = float(np.nanmin(d))
        self._data_max = float(np.nanmax(d))
        self._zoom_level = 1.0
        self._auto_stretch()   # sets sliders + draws

    def _auto_stretch(self):
        if self._stacked_data is None:
            return
        try:
            interval = ZScaleInterval()
            vmin, vmax = interval.get_limits(self._stacked_data)
        except Exception:
            interval = PercentileInterval(99.5)
            vmin, vmax = interval.get_limits(self._stacked_data)

        span = self._data_max - self._data_min or 1.0
        b = max(0.0, (vmin - self._data_min) / span)
        w = min(1.0, (vmax - self._data_min) / span)
        self.black_level.set(round(b, 4))
        self.white_level.set(round(w, 4))
        self._draw_preview()
        self._draw_histogram()

    def _on_level_changed(self):
        if self._level_after_id:
            self.root.after_cancel(self._level_after_id)
        self._level_after_id = self.root.after(40, self._draw_preview_and_hist)

    def _draw_preview_and_hist(self):
        self._draw_preview()
        self._update_hist_lines()

    def _draw_preview(self):
        if self._stacked_data is None:
            return

        b = self.black_level.get()
        w = self.white_level.get()
        if w <= b:
            w = b + 1e-6

        span = self._data_max - self._data_min or 1.0
        vmin = self._data_min + b * span
        vmax = self._data_min + w * span

        normed = np.clip((self._stacked_data - vmin) / (vmax - vmin), 0.0, 1.0)
        uint8  = (normed * 255).astype(np.uint8)
        img    = Image.fromarray(uint8, mode="L")

        # Fit to canvas (respecting zoom)
        cw = self._canvas.winfo_width()  or 800
        ch = self._canvas.winfo_height() or 600
        ih, iw = uint8.shape
        if self._zoom_level == 1.0:
            scale = min(cw / iw, ch / ih, 1.0)
        else:
            scale = self._zoom_level
        new_w = max(1, int(iw * scale))
        new_h = max(1, int(ih * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)

        self._tk_image = ImageTk.PhotoImage(img)
        self._canvas.delete("all")
        self._canvas.create_image(new_w // 2, new_h // 2,
                                  image=self._tk_image, anchor="center")
        self._canvas.configure(scrollregion=(0, 0, new_w, new_h))

    def _draw_histogram(self):
        if self._stacked_data is None:
            return
        ax = self._hist_ax
        ax.clear()
        ax.set_facecolor("#12121e")

        flat = self._stacked_data.ravel()
        lo, hi = np.nanpercentile(flat, 0.1), np.nanpercentile(flat, 99.9)
        clipped = flat[(flat >= lo) & (flat <= hi)]

        ax.hist(clipped, bins=256, color="#4a9eff", alpha=0.7, histtype="stepfilled",
                linewidth=0)
        ax.set_xlim(lo, hi)
        ax.tick_params(colors=TEXT_COLOR, labelsize=7)
        for sp in ax.spines.values():
            sp.set_color("#333355")

        # Level lines
        span = self._data_max - self._data_min or 1.0
        vmin = self._data_min + self.black_level.get() * span
        vmax = self._data_min + self.white_level.get() * span
        self._black_vline = ax.axvline(vmin, color="#ff6060", linewidth=1.5, picker=6)
        self._white_vline = ax.axvline(vmax, color="#60ff60", linewidth=1.5, picker=6)

        self._hist_fig.canvas.draw_idle()

    def _update_hist_lines(self):
        if self._stacked_data is None:
            return
        if self._black_vline is None:
            self._draw_histogram()
            return
        span = self._data_max - self._data_min or 1.0
        vmin = self._data_min + self.black_level.get() * span
        vmax = self._data_min + self.white_level.get() * span
        self._black_vline.set_xdata([vmin, vmin])
        self._white_vline.set_xdata([vmax, vmax])
        self._hist_fig.canvas.draw_idle()

    # -- Histogram drag --------------------------------------------------------
    def _hist_press(self, event):
        if event.xdata is None:
            return
        span = self._data_max - self._data_min or 1.0
        vmin = self._data_min + self.black_level.get() * span
        vmax = self._data_min + self.white_level.get() * span
        db = abs(event.xdata - vmin)
        dw = abs(event.xdata - vmax)
        tol = (self._hist_ax.get_xlim()[1] - self._hist_ax.get_xlim()[0]) * 0.03
        if db < tol and db <= dw:
            self._hist_dragging = "black"
        elif dw < tol:
            self._hist_dragging = "white"

    def _hist_motion(self, event):
        if self._hist_dragging is None or event.xdata is None:
            return
        span = self._data_max - self._data_min or 1.0
        norm_v = max(0.0, min(1.0, (event.xdata - self._data_min) / span))
        if self._hist_dragging == "black":
            if norm_v < self.white_level.get():
                self.black_level.set(round(norm_v, 4))
        else:
            if norm_v > self.black_level.get():
                self.white_level.set(round(norm_v, 4))
        self._on_level_changed()

    def _hist_release(self, event):
        self._hist_dragging = None

    # -- Zoom ------------------------------------------------------------------
    def _on_mousewheel(self, event):
        factor = 1.1 if event.delta > 0 else 0.9
        self._zoom(factor)

    def _zoom(self, factor):
        self._zoom_level = max(0.1, min(20.0, self._zoom_level * factor))
        self._draw_preview()

    def _on_canvas_resize(self, event):
        if self._resize_after_id:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(150, self._draw_preview)

    # -- Level bump ------------------------------------------------------------
    def _bump(self, which, delta):
        if which == "black":
            v = max(0.0, min(self.white_level.get() - 0.001,
                             self.black_level.get() + delta))
            self.black_level.set(round(v, 4))
        else:
            v = max(self.black_level.get() + 0.001, min(1.0,
                    self.white_level.get() + delta))
            self.white_level.set(round(v, 4))
        self._on_level_changed()

    # =========================================================================
    # Save stacked FITS manually
    # =========================================================================
    def _save_fits(self):
        if self._stacked_data is None:
            messagebox.showinfo("Nothing to save", "Stack some frames first.")
            return
        out_path = filedialog.asksaveasfilename(
            title="Save stacked FITS",
            defaultextension=".fits",
            filetypes=[("FITS files", "*.fits *.fit *.fts"), ("All files", "*.*")]
        )
        if not out_path:
            return
        hdu = fits.PrimaryHDU(data=self._stacked_data)
        hdu.writeto(out_path, overwrite=True)
        self._log_append(f"Manually saved: {out_path}")
        self._set_status(f"Saved: {Path(out_path).name}")

    # =========================================================================
    # Log helpers
    # =========================================================================
    def _log_append(self, text):
        def _do():
            self._log.configure(state="normal")
            self._log.insert("end", text + "\n")
            self._log.see("end")
            self._log.configure(state="disabled")
        self.root.after(0, _do)

    def _log_clear(self):
        self._log.configure(state="normal")
        self._log.delete("1.0", "end")
        self._log.configure(state="disabled")

    def _set_status(self, msg):
        self.root.after(0, lambda: self._status_lbl.configure(text=msg))

    # =========================================================================
    # Help dialogs
    # =========================================================================
    def _help_window(self, title, content, font_scale=1.0, show_toc=False,
                     geometry="780x640"):
        """Generic scrollable help window with optional TOC, search, and font scaling."""
        win = tk.Toplevel(self.root)
        win.title(title)
        win.geometry(geometry)
        win.configure(bg=BG_COLOR)
        win.resizable(True, True)

        # Title bar
        tk.Label(win, text=title, bg=NAV_COLOR, fg=NAV_FG,
                 font=("Segoe UI", 14, "bold"),
                 pady=10).pack(fill="x")

        # ── Search bar ─────────────────────────────────────────────────────────
        sf = tk.Frame(win, bg=FRAME_COLOR, pady=5)
        sf.pack(fill="x")
        tk.Label(sf, text="Search:", bg=FRAME_COLOR, fg=TEXT_COLOR,
                 font=("Segoe UI", 11)).pack(side="left", padx=(10, 4))
        search_var = tk.StringVar()
        se = tk.Entry(sf, textvariable=search_var, bg="#1a1a2e", fg=TEXT_COLOR,
                      insertbackground=TEXT_COLOR, font=("Segoe UI", 11),
                      width=26, relief="flat")
        se.pack(side="left", padx=2)
        match_lbl = tk.Label(sf, text="", bg=FRAME_COLOR, fg=ACCENT,
                             font=("Segoe UI", 10), width=12, anchor="w")
        match_lbl.pack(side="left", padx=6)

        win._search_matches = []
        win._search_idx     = 0
        _bkw = dict(relief="flat", font=("Segoe UI", 10), cursor="hand2",
                    padx=8, pady=2)

        # ── Scrollable text ────────────────────────────────────────────────────
        frame = tk.Frame(win, bg=BG_COLOR)
        frame.pack(fill="both", expand=True, padx=12, pady=(6, 2))
        sb  = ttk.Scrollbar(frame)
        sb.pack(side="right", fill="y")

        s   = font_scale
        txt = tk.Text(frame, bg=LOG_BG, fg=TEXT_COLOR,
                      font=("Segoe UI", round(11 * s)), wrap="word",
                      relief="flat", padx=14, pady=10,
                      yscrollcommand=sb.set, state="normal",
                      cursor="arrow")
        sb.config(command=txt.yview)
        txt.pack(fill="both", expand=True)

        # Tag styles (scaled)
        txt.tag_configure("h1",   font=("Segoe UI", round(14*s), "bold"),
                          foreground=ACCENT,    spacing1=round(14*s), spacing3=round(4*s))
        txt.tag_configure("h2",   font=("Segoe UI", round(12*s), "bold"),
                          foreground="#a0c8ff", spacing1=round(10*s), spacing3=round(2*s))
        txt.tag_configure("body", font=("Segoe UI", round(11*s)),
                          foreground=TEXT_COLOR,spacing1=round(2*s),  spacing3=round(2*s))
        txt.tag_configure("code", font=("Consolas", round(10*s)),
                          foreground="#c8e0a0", background="#1a1a2e",
                          spacing1=round(2*s),  spacing3=round(2*s))
        txt.tag_configure("note", font=("Segoe UI", round(10*s), "italic"),
                          foreground="#aaaacc", spacing1=round(2*s),  spacing3=round(4*s))
        txt.tag_configure("toc_head", font=("Segoe UI", round(12*s), "bold"),
                          foreground=ACCENT,    spacing1=round(10*s), spacing3=round(4*s))
        txt.tag_configure("toc_link", font=("Segoe UI", round(11*s)),
                          foreground="#4a9eff", spacing1=round(1*s),  spacing3=round(1*s))
        txt.tag_configure("search_hi", background="#f0c040", foreground="#1e1e2e")

        # ── Build TOC ──────────────────────────────────────────────────────────
        if show_toc:
            h2_sections = []
            for i, (tag, text) in enumerate(content):
                if tag == "h2":
                    clean_title = text.strip().strip("-").strip()
                    h2_sections.append((clean_title, f"sec_{i}"))

            if h2_sections:
                txt.insert("end", "Contents\n", "toc_head")
                for clean_title, mark_name in h2_sections:
                    link_tag = f"lnk_{mark_name}"
                    txt.tag_configure(link_tag, font=("Segoe UI", round(11*s)),
                                      foreground="#4a9eff")
                    txt.insert("end", f"  {clean_title}\n", ("toc_link", link_tag))
                    def _jump(event, m=mark_name, t=txt):
                        if m in t.mark_names():
                            t.see(m)
                    txt.tag_bind(link_tag, "<Button-1>", _jump)
                    txt.tag_bind(link_tag, "<Enter>",
                                 lambda e, tw=txt: tw.configure(cursor="hand2"))
                    txt.tag_bind(link_tag, "<Leave>",
                                 lambda e, tw=txt: tw.configure(cursor="arrow"))
                txt.insert("end", "\n", "body")

        # ── Insert content with section marks ──────────────────────────────────
        for i, (tag, text) in enumerate(content):
            if tag == "h2" and show_toc:
                mark = f"sec_{i}"
                # Capture the insertion point BEFORE the insert.
                # insert("end") places text just before the implicit trailing
                # newline, i.e. at the position currently held by "end-1c".
                # After the insert that frozen "L.C" string refers to the first
                # character of the h2 text -- exactly where we want the mark.
                start_pos = txt.index("end-1c")
                txt.insert("end", text + "\n", tag)
                txt.mark_set(mark, start_pos)
            else:
                txt.insert("end", text + "\n", tag)

        txt.configure(state="disabled")

        # ── Search logic ───────────────────────────────────────────────────────
        def do_search(event=None):
            q = search_var.get().strip()
            txt.tag_remove("search_hi", "1.0", "end")
            win._search_matches = []
            win._search_idx = 0
            if not q:
                match_lbl.configure(text="")
                return
            start = "1.0"
            while True:
                pos = txt.search(q, start, stopindex="end", nocase=True)
                if not pos:
                    break
                ep = f"{pos}+{len(q)}c"
                txt.tag_add("search_hi", pos, ep)
                win._search_matches.append(pos)
                start = ep
            n = len(win._search_matches)
            if n:
                match_lbl.configure(text=f"1 of {n}")
                txt.see(win._search_matches[0])
            else:
                match_lbl.configure(text="No matches")

        def nav_next(event=None):
            if not win._search_matches: return
            win._search_idx = (win._search_idx + 1) % len(win._search_matches)
            txt.see(win._search_matches[win._search_idx])
            match_lbl.configure(text=f"{win._search_idx + 1} of {len(win._search_matches)}")

        def nav_prev(event=None):
            if not win._search_matches: return
            win._search_idx = (win._search_idx - 1) % len(win._search_matches)
            txt.see(win._search_matches[win._search_idx])
            match_lbl.configure(text=f"{win._search_idx + 1} of {len(win._search_matches)}")

        def clear_search():
            search_var.set("")
            txt.tag_remove("search_hi", "1.0", "end")
            match_lbl.configure(text="")
            win._search_matches = []
            win._search_idx = 0

        se.bind("<Return>",   do_search)
        se.bind("<KP_Enter>", do_search)

        tk.Button(sf, text="Find",   command=do_search,
                  bg="#1a3060", fg="white", **_bkw).pack(side="left", padx=2)
        tk.Button(sf, text="< Prev", command=nav_prev,
                  bg="#1a3060", fg="white", **_bkw).pack(side="left", padx=2)
        tk.Button(sf, text="Next >", command=nav_next,
                  bg="#1a3060", fg="white", **_bkw).pack(side="left", padx=2)
        tk.Button(sf, text="X",      command=clear_search,
                  bg="#3a1a1a", fg="#ff8888", **_bkw).pack(side="left", padx=4)

        tk.Button(win, text="Close", command=win.destroy,
                  bg=NAV_COLOR, fg=NAV_FG, relief="flat",
                  font=("Segoe UI", 11), padx=16, pady=4,
                  cursor="hand2").pack(pady=(0, 10))

    # -- User Guide ------------------------------------------------------------
    def _show_user_guide(self):
        content = [
            ("h1", "SpeckleStack -- User Guide"),
            ("body",
             "SpeckleStack is a GUI front-end for stacking short-exposure FITS images of a "
             "single star -- particularly speckle interferometry data. It loads all FITS "
             "frames in a folder, optionally aligns them, combines them into one "
             "high-quality stacked image, and lets you preview and save the result. "
             "Designed for photometry of single-star narrow-field data."),

            ("h2", "--- Quick Start ---"),
            ("body",
             "1.  Click Browse Input and select the folder containing your raw FITS frames.\n"
             "2.  Click Browse Output and select where the stacked FITS will be saved.\n"
             "    If left blank, the output goes to the same folder as the input.\n"
             "3.  Choose your stacking options (see below).\n"
             "4.  Click > STACK FRAMES. Progress appears in the Activity Log.\n"
             "5.  When complete, the stacked image appears in the preview panel.\n"
             "    Adjust levels and click Save FITS... for an additional copy."),

            ("h2", "--- Stacking Options ---"),
            ("body", "Combine method -- how the aligned frames are merged into one image:"),
            ("code",
             "  median  [Default]\n"
             "      At each pixel position, takes the middle value across all frames\n"
             "      after sorting them by brightness. Naturally rejects outliers such\n"
             "      as cosmic rays, hot pixels, and satellite trails without any\n"
             "      additional processing. The most robust choice for most datasets.\n"
             "      Module: numpy.nanmedian\n\n"
             "  mean\n"
             "      At each pixel, averages all frame values. Theoretically gives\n"
             "      slightly higher SNR than median on perfectly clean data, but is\n"
             "      sensitive to outliers. Best used with sigma-clipping enabled.\n"
             "      Module: numpy.nanmean\n\n"
             "  sum\n"
             "      Adds all pixel values together. Pixel values scale linearly with\n"
             "      frame count. Useful when you need to preserve total photon counts\n"
             "      or integrate signal for faint-source work.\n"
             "      Module: numpy.nansum"),
            ("body",
             "3-sigma clipping -- an optional pre-processing step applied before "
             "combining. For each pixel position across all frames, values that deviate "
             "more than 3 standard deviations from the per-pixel median are masked out "
             "and excluded from the combine. This rejects cosmic ray hits and transient "
             "artefacts without discarding entire frames. Works best with large frame "
             "counts (100+) where the statistics are reliable.\n"
             "Module: astropy.stats.sigma_clip"),
            ("body",
             "Auto-select best reference frame [default: ON] -- when checked, SpeckleStack "
             "scores every loaded frame using normalized variance (variance / mean) before "
             "aligning. This is a fast, parameter-free sharpness metric: a sharper frame "
             "has stronger high-frequency content and therefore higher variance relative "
             "to its mean brightness. The frame with the highest score is chosen as the "
             "alignment reference automatically. The selected frame index and its score "
             "are reported in the Activity Log and in the companion report file.\n\n"
             "Reference frame index -- when auto-select is OFF, you specify the reference "
             "frame manually by its index (0 = first frame). Try 1 or 2 if the first "
             "frame appears blurry or poorly centred. The spinbox is disabled while "
             "auto-select is ON."),

            ("h2", "--- How Cross-Correlation Alignment Works ---"),
            ("body",
             "Cross-correlation alignment finds the precise pixel offset between each "
             "frame and the reference frame, then shifts the frame to remove that offset "
             "before stacking. It works with a single dominant bright source and does "
             "not require multiple stars in the field -- making it ideal for speckle "
             "and other single-star narrow-field data."),
            ("body", "The process for each frame is:"),
            ("code",
             "  Step 1 -- Compute the 2D FFT of both the reference frame and the\n"
             "            target frame.\n"
             "            Module: numpy.fft (internally, via scikit-image)\n\n"
             "  Step 2 -- Compute the normalised cross-power spectrum:\n"
             "            divide the element-wise product of the two FFTs by its\n"
             "            own absolute value. This isolates pure phase information\n"
             "            and suppresses amplitude differences between frames\n"
             "            (brightness changes, transparency variations).\n\n"
             "  Step 3 -- Compute the inverse FFT of the cross-power spectrum.\n"
             "            The result is a correlation surface -- a 2D array whose\n"
             "            peak indicates the shift (dy, dx) between the two frames.\n\n"
             "  Step 4 -- Upsample the correlation surface by a factor of 100\n"
             "            around the peak to locate it to 1/100th of a pixel\n"
             "            (~0.01 px accuracy). This is what makes it 'sub-pixel'.\n"
             "            Module: skimage.registration.phase_cross_correlation\n"
             "                    (upsample_factor=100)\n\n"
             "  Step 5 -- Apply the fractional (dy, dx) shift to the frame using\n"
             "            spline interpolation, physically moving the image data\n"
             "            to the corrected position.\n"
             "            Module: scipy.ndimage.shift\n\n"
             "  Step 6 -- Log the shift to the Activity Log:\n"
             "            Frame 042  shift=(+1.23, -0.47 px)"),
            ("body",
             "The sub-pixel accuracy matters because atmospheric seeing and tracking "
             "drift cause shifts of fractions of a pixel between frames. Rounding to "
             "the nearest whole pixel (the old approach) accumulated smearing across "
             "1000 frames. The current method preserves sharpness by correcting each "
             "frame to 0.01 px precision before combining."),
            ("note",
             "Tip: auto-select is the recommended default. If alignment looks off on "
             "a particular dataset, uncheck it and manually enter a known-good frame "
             "index (e.g., one you have inspected in the FITS viewer)."),


            ("h2", "--- Preview Controls ---"),
            ("body",
             "After stacking the result is displayed in the right-hand canvas. "
             "The preview is a normalised 8-bit rendering of the float32 FITS data "
             "for display only -- it does not affect the saved FITS file."),
            ("body",
             "Black Level slider -- sets the data value that maps to pure black. "
             "Increasing it clips the faint background and raises contrast. "
             "The [-] and [+] buttons nudge by 0.001 for fine control.\n\n"
             "White Level slider -- sets the data value that maps to pure white. "
             "Decreasing it saturates bright features to reveal faint detail.\n\n"
             "Both sliders operate on a normalised 0.0-1.0 scale mapped across\n"
             "the full data range (min to max ADU) of the stacked image."),
            ("body",
             "Histogram -- shows the pixel value distribution of the stacked image "
             "(matplotlib, blue filled curve). The red vertical line marks the black "
             "level; the green line marks the white level. Drag either line directly "
             "on the histogram to adjust levels interactively."),
            ("body",
             "Auto Stretch -- applies ZScale normalisation (the algorithm used by "
             "DS9 and IRAF) to automatically choose black/white levels that reveal "
             "image structure without saturating stars. Uses a linear fit to the "
             "sorted pixel values to find a robust stretch.\n"
             "Module: astropy.visualization.ZScaleInterval\n"
             "Fallback: astropy.visualization.PercentileInterval (99.5%)"),
            ("body",
             "Mouse-wheel -- zooms the preview in and out (factor 1.1 per step). "
             "The image is re-rendered at the new scale using Lanczos resampling.\n"
             "Module: PIL.Image.resize (LANCZOS)"),

            ("h2", "--- Output File Naming ---"),
            ("body",
             "Output files are named automatically from the first frame's FITS header. "
             "A run timestamp (HHMMSS) is appended to every filename to prevent "
             "overwriting previous runs with the same settings:"),
            ("code",
             "  <OBJECT>_<DATE-OBS>_<FILTER>_<method>_<align>[_sc]_stack_<N>fr_<HHMMSS>.fits\n\n"
             "  <align> codes:\n"
             "    xcorr    -- cross-correlation alignment enabled\n"
             "    noalign  -- alignment disabled\n\n"
             "  _sc      -- present only when sigma-clipping was enabled\n"
             "  <FILTER> -- taken from the FITS header FILTER keyword\n"
             "              (omitted if the keyword is absent)\n\n"
             "  Example:\n"
             "    22045p1551_20251003_SR_median_xcorr_sc_stack_1000fr_143022.fits"),
            ("body",
             "The alignment method is also stored in the FITS header as the ALIGNMTH "
             "keyword for traceability. If OBJECT or DATE-OBS are absent from the "
             "header, defaults of 'TARGET' and a blank date are used."),

            ("h2", "--- Stack Report (.txt) ---"),
            ("body",
             "A companion text report is saved automatically alongside every FITS "
             "output, with the same stem name and a _report.txt suffix:"),
            ("code",
             "  22045p1551_20251003_median_xcorr_sc_stack_1000fr_143022_report.txt"),
            ("body",
             "The report contains:\n"
             "  * Object, date, telescope, instrument, filter, exposure time\n"
             "  * Stack parameters: frames, method, alignment, sigma-clip, ref frame\n"
             "  * Image statistics: min, max, mean, median, std dev (whole image)\n"
             "  * Background: mean and std dev measured from four 50x50 corner patches\n"
             "    (away from the star -- this is the true noise floor for photometry)\n"
             "  * Peak value, peak pixel position (x, y)\n"
             "  * Signal above background (Peak - BG mean)\n"
             "  * SNR: (Peak - BG mean) / BG std dev\n"
             "  * Estimated FWHM in pixels (half-power radius x2, circular approx)\n"
             "  * Pixel value percentiles: p1, p5, p25, p50, p75, p95, p99\n"
             "  * Output filenames for cross-reference"),
            ("note",
             "For photometry: use BG std dev as your noise metric, not whole-image "
             "std dev. BG std dev measures the actual sky/read noise floor. "
             "SNR = (Peak - BG) / BG std dev is the peak signal-to-noise ratio."),

            ("h2", "--- Supported File Extensions ---"),
            ("code", "  .fits  .fit  .fts  .FITS  .FIT  .FTS"),
            ("body",
             "Files are sorted alphabetically before loading. All frames must share "
             "the same image dimensions (same detector, same binning)."),

            ("h2", "--- Python Modules & Their Roles ---"),
            ("body",
             "All modules are installed automatically on first launch if not already "
             "present. They are installed once into your Python environment and do not "
             "need to be reinstalled on subsequent launches."),
            ("code",
             "  astropy\n"
             "      astropy.io.fits      -- reads and writes FITS files; handles\n"
             "                             multi-extension FITS, header access,\n"
             "                             and float32 output\n"
             "      astropy.stats        -- sigma_clip: masks outlier pixels before\n"
             "                             combining (3-sigma clipping option)\n"
             "      astropy.visualization -- ZScaleInterval / PercentileInterval:\n"
             "                             auto-stretch for the preview display\n\n"
             "  numpy\n"
             "      Core array maths for all pixel operations.\n"
             "      nanmedian / nanmean / nansum -- combine methods\n"
             "      fft -- used internally by scikit-image for the FFT step\n"
             "      percentile -- report statistics\n"
             "      argmax -- selects the highest-scoring frame for auto-ref\n\n"
             "  scikit-image  (skimage)\n"
             "      skimage.registration.phase_cross_correlation\n"
             "          Finds the sub-pixel (dy, dx) shift between two images\n"
             "          using FFT phase correlation with upsampled peak detection.\n"
             "          upsample_factor=100 gives ~0.01 px accuracy.\n\n"
             "  scipy\n"
             "      scipy.ndimage.shift  -- applies the fractional pixel shift\n"
             "          returned by phase_cross_correlation to each frame using\n"
             "          spline interpolation. Accepts float offsets directly.\n\n"
             "  Pillow  (PIL)\n"
             "      PIL.Image            -- converts the float32 stack to an 8-bit\n"
             "          image for preview display after black/white level scaling\n"
             "      PIL.ImageTk          -- bridges PIL images into tkinter canvas\n"
             "      Image.resize(LANCZOS) -- high-quality zoom resampling\n\n"
             "  matplotlib\n"
             "      matplotlib.figure / FigureCanvasTkAgg\n"
             "          Renders the pixel histogram panel embedded in the GUI.\n"
             "          Provides the draggable black/white level lines.\n\n"
             "  tkinter  (built into Python)\n"
             "      The GUI framework. All windows, panels, sliders, buttons,\n"
             "          checkboxes, and the canvas are tkinter widgets.\n\n"
             "  openpyxl  (separate utility)\n"
             "      Used by make_comparison.py to generate the comparative\n"
             "          analysis spreadsheet from multiple _report.txt files.\n"
             "          Not required by the main stacking app."),
        ]
        self._help_window("SpeckleStack -- User Guide", content,
                          font_scale=1.5, show_toc=True, geometry="980x820")

    # -- Revision History ------------------------------------------------------
    def _show_rev_history(self):
        content = [
            ("h1", "SpeckleStack -- Revision History"),

            ("h2", "v1.3.0  --  2026-04-03"),
            ("body",
             "*  Auto-select best reference frame (checkbox, default ON).\n"
             "   Scores every loaded frame by normalized variance (variance / mean),\n"
             "   a parameter-free sharpness metric: sharper frames have higher spatial\n"
             "   frequency content and therefore higher variance relative to their mean.\n"
             "   The highest-scoring frame is automatically chosen as the alignment\n"
             "   reference. The selected frame index and its score are logged to the\n"
             "   Activity Log and recorded in the companion report.\n"
             "*  Reference frame spinbox disabled while auto-select is ON;\n"
             "   re-enabled for manual entry when unchecked.\n"
             "*  Report now records whether the reference frame was auto or manual.\n"
             "*  Copyright notice and no-warranties disclaimer added to About dialog.\n"
             "*  Version bumped to 1.3.0."),

            ("h2", "v1.2.0  --  2026-04-03"),
            ("body",
             "*  App renamed from AstroAlign to SpeckleStack.\n"
             "*  Python file renamed to specklestack.py.\n"
             "*  Astroalign removed -- cross-correlation is the sole alignment method.\n"
             "   SpeckleStack is designed for single-star narrow-field data only.\n"
             "*  Filter keyword (from FITS header FILTER) now included in output\n"
             "   filenames: <OBJECT>_<DATE>_<FILTER>_<method>_<align>_stack_<N>fr_<ts>.fits\n"
             "   Example: 22045p1551_20251003_SR_median_xcorr_stack_1000fr_143022.fits\n"
             "*  Version bumped to 1.2.0."),

            ("h2", "v1.1.0  --  2026-04-03"),
            ("body",
             "*  Cross-correlation alignment upgraded to sub-pixel accuracy using\n"
             "   skimage.registration.phase_cross_correlation (upsample factor 100,\n"
             "   giving ~0.01 px precision). Replaces the previous integer-only\n"
             "   numpy FFT implementation. Produces a tighter PSF on stacked output.\n"
             "*  scikit-image added to the auto-install dependency list.\n"
             "*  Alignment method selector moved to its own row below the Align\n"
             "   frames checkbox for visibility on narrower displays.\n"
             "*  Alignment method included in output filename (xcorr / aa / noalign).\n"
             "*  Sigma-clipping flag included in output filename (_sc suffix).\n"
             "*  Timestamp suffix added to every output filename to prevent\n"
             "   overwriting previous runs.\n"
             "*  Companion _report.txt file written automatically after each stack\n"
             "   (image stats, background, SNR, FWHM, percentiles).\n"
             "*  ALIGNMTH keyword written into the output FITS header.\n"
             "*  Left panel widened to 560 px; window defaults to 1600x812.\n"
             "*  About text updated."),

            ("h2", "v1.0.0  --  2026-04-03"),
            ("body",
             "*  Initial release.\n"
             "*  GUI front-end wrapping stack_fits.py.\n"
             "*  Browse input / output folders.\n"
             "*  Stacking options: combine method (median / mean / sum),\n"
             "   integer-pixel cross-correlation alignment, 3-sigma clipping,\n"
             "   reference frame index.\n"
             "*  Background-threaded stacking with live Activity Log and progress bar.\n"
             "*  Preview canvas with ZScale auto-stretch.\n"
             "*  Black / white level sliders with +/-0.001 bump buttons.\n"
             "*  Draggable level lines on histogram.\n"
             "*  Mouse-wheel zoom on preview.\n"
             "*  Auto-saves stacked FITS on completion; manual Save FITS... option.\n"
             "*  Help menu with User Guide, Revision History, and About.\n"
             "*  Auto-installs missing dependencies (astropy, astroalign, numpy,\n"
             "   scipy, Pillow, matplotlib) on first launch."),
        ]
        self._help_window("SpeckleStack -- Revision History", content)

    # -- About -----------------------------------------------------------------
    def _show_about(self):
        content = [
            ("h1", f"SpeckleStack  v{APP_VERSION}"),
            ("body",
             "A GUI front-end for stacking narrow-FOV speckle FITS images\n"
             "of a single star."),
            ("body", "Built with:  Python - tkinter - astropy - numpy - scipy - scikit-image - Pillow - matplotlib"),
            ("note",  "stack_fits.py must be present in the same folder as this script."),
            ("body", "(c) 2026 Art Trail. All rights reserved."),
            ("note",
             "Provided as-is, without warranty of any kind, express or implied. "
             "Use at your own risk. The author is not liable for any loss or damage "
             "arising from use of this software."),
        ]
        self._help_window(f"About SpeckleStack v{APP_VERSION}", content)


# -----------------------------------------------------------------------------
def main():
    root = tk.Tk()
    app  = SpeckleStackGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
