# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 09:20:15 2025

@author: Admin
"""

import os, time, threading, math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# -------- SPI / GPIO (simulate if not available) --------
SIMULATE = False
try:
    import spidev
except Exception:
    spidev = None
    SIMULATE = True

# -------- AI / Data --------
import numpy as np
from joblib import dump, load
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics.pairwise import cosine_similarity

# -------- Orange3 (optional) --------
try:
    import Orange
    ORANGE_OK = True
except Exception:
    ORANGE_OK = False

# ===================== Feature Extraction =====================
def bytes_from_file(path):
    with open(path, "rb") as f:
        return f.read()

def extract_features_from_bytes(b: bytes) -> np.ndarray:
    """Feature vector:
       - 256-bin normalized histogram of bytes
       - mean, std of bytes
       - Shannon entropy (log2)
       - log10(size_kb + eps)
    """
    if not b:
        b = b"\x00"
    arr = np.frombuffer(b, dtype=np.uint8)
    hist, _ = np.histogram(arr, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    hist_norm = hist / max(len(arr), 1)

    p = hist_norm[hist_norm > 0]
    entropy = -np.sum(p * np.log2(p)) if p.size else 0.0

    mean = float(arr.mean())
    std = float(arr.std())
    size_kb = math.log10(len(arr) / 1024.0 + 1e-6)
    return np.concatenate([hist_norm, [mean, std, entropy, size_kb]]).astype(np.float32)

def extract_features_from_files(paths, label):
    X, y = [], []
    for p in paths:
        try:
            X.append(extract_features_from_bytes(bytes_from_file(p)))
            y.append(label)
        except Exception as e:
            print(f"Skip {p}: {e}")
    return (np.vstack(X) if X else np.empty((0, 261), dtype=np.float32),
            np.array(y, dtype=int))

# ===================== Main App =====================
class AioDriverApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AIO Driver Manager + AI Debug (sklearn + Orange3)")
        self.root.geometry("1040x680")

        # Runtime state
        self.spi = None
        self.model = None
        self.last_read_bytes = None
        self.driver_bytes = None
        self.driver_path = None

        # ---- Styles ----
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except:
            pass
        style.configure("Treeview", rowheight=26)
        style.configure("TProgressbar", thickness=16)

        # ---- Toolbar ----
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")

        self.btn_read = ttk.Button(bar, text="Read from CPU", command=self.read_from_cpu)
        self.btn_write = ttk.Button(bar, text="Write to CPU", command=self.write_to_cpu)
        self.btn_pick_driver = ttk.Button(bar, text="Select Custom Driver", command=self.pick_driver)

        self.btn_train = ttk.Button(bar, text="Train Model (GOOD then BAD)", command=self.train_model_dialog)
        self.btn_save = ttk.Button(bar, text="Save Model", command=self.save_model)
        self.btn_load = ttk.Button(bar, text="Load Model", command=self.load_model)

        self.btn_check = ttk.Button(bar, text="Check Compatibility (CPU ↔ Driver)", command=self.check_compatibility)

        for i, b in enumerate([self.btn_read, self.btn_write, self.btn_pick_driver,
                               self.btn_train, self.btn_save, self.btn_load,
                               self.btn_check]):
            b.grid(row=0, column=i, padx=5, pady=2)

        # ---- Progress + Status ----
        ps = ttk.Frame(root, padding=(8, 0))
        ps.pack(fill="x")
        self.progress = ttk.Progressbar(ps, orient="horizontal", mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=2, pady=6)
        self.status = ttk.Label(ps, text="Ready.")
        self.status.pack(anchor="w", padx=2)

        # ---- Treeview log ----
        self.tree = ttk.Treeview(root, columns=("col1", "col2"), show="headings", height=20)
        self.tree.heading("col1", text="Item")
        self.tree.heading("col2", text="Value")
        self.tree.column("col1", width=320, anchor="w")
        self.tree.column("col2", width=690, anchor="w")
        self.tree.pack(fill="both", expand=True, padx=8, pady=8)

        # SPI init (non-blocking)
        threading.Thread(target=self._init_spi, daemon=True).start()

    # --------------- SPI ---------------
    def _init_spi(self):
        self._set_status("Initializing SPI...")
        self._pulse_progress(30, 10)
        if SIMULATE:
            self.spi = None
            self._log("SPI", "Simulation mode (spidev not available).")
            self._set_status("SPI ready (simulated).")
            return
        try:
            spi = spidev.SpiDev()
            spi.open(0, 0)      # bus 0, CE0
            spi.max_speed_hz = 500000
            spi.mode = 0b00
            self.spi = spi
            self._log("SPI", "Opened /dev/spidev0.0 @ 500 kHz, mode 0")
            self._set_status("SPI ready.")
        except Exception as e:
            self._log("SPI Error", str(e))
            self._set_status("SPI failed; using simulation.")
            self.spi = None

    # --------------- UI helpers ---------------
    def _log(self, item, value):
        self.tree.insert("", "end", values=(item, value))
        self.tree.yview_moveto(1.0)
        self.root.update_idletasks()

    def _set_status(self, txt):
        self.status.config(text=txt)
        self.root.update_idletasks()

    def _set_progress(self, v, maxv=100):
        self.progress["maximum"] = maxv
        self.progress["value"] = v
        self.root.update_idletasks()

    def _pulse_progress(self, steps, delay_ms=30):
        self._set_progress(0, steps)
        for i in range(steps):
            self._set_progress(i + 1, steps)
            self.root.after(delay_ms)
            self.root.update()

    # --------------- Read / Write ---------------
    def read_from_cpu(self):
        nbytes = self._ask_size("Read size (bytes)", default="4096")
        if nbytes is None:
            return
        try:
            nbytes = int(nbytes)
            if nbytes <= 0 or nbytes > 10_000_000:
                raise ValueError
        except:
            messagebox.showerror("Invalid size", "Enter a positive integer <= 10,000,000.")
            return

        self._set_status(f"Reading {nbytes} bytes from CPU...")
        self._set_progress(0, nbytes)
        out = bytearray()
        chunk = 4096

        try:
            for offset in range(0, nbytes, chunk):
                to_do = min(chunk, nbytes - offset)
                if self.spi:
                    resp = self.spi.xfer2([0x00] * to_do)  # clock data in
                    out.extend(resp)
                else:
                    # simulate bytes
                    resp = np.random.randint(0, 256, size=to_do, dtype=np.uint8).tobytes()
                    out.extend(resp)

                self._set_progress(offset + to_do, nbytes)
                if to_do >= 16:
                    sample = " ".join(f"{b:02X}" for b in out[-to_do:][:16])
                    self._log("READ", f"{offset:08X}+{to_do}: {sample} ...")

            self.last_read_bytes = bytes(out)
            self._log("READ DONE", f"{len(out)} bytes")
            self._set_status("Read complete.")
        except Exception as e:
            self._log("READ ERROR", str(e))
            self._set_status("Read failed.")

    def write_to_cpu(self):
        path = filedialog.askopenfilename(title="Select driver file",
                                          filetypes=[("Binary", "*.bin *.drv *.fw *.img"), ("All files", "*.*")])
        if not path:
            return
        try:
            data = bytes_from_file(path)
        except Exception as e:
            messagebox.showerror("File error", str(e))
            return

        n = len(data)
        self._log("WRITE", f"{os.path.basename(path)} ({n} bytes)")
        self._set_status(f"Uploading {n} bytes...")
        self._set_progress(0, n)

        chunk = 4096
        try:
            for offset in range(0, n, chunk):
                block = data[offset: offset + chunk]
                if self.spi:
                    self.spi.xfer2(list(block))
                else:
                    time.sleep(0.001)  # simulate transfer
                self._set_progress(offset + len(block), n)
                if len(block) >= 16:
                    sample = " ".join(f"{b:02X}" for b in block[:16])
                    self._log("WRITE", f"{offset:08X}+{len(block)}: {sample} ...")

            self._log("WRITE DONE", f"{n} bytes")
            self._set_status("Upload complete.")
        except Exception as e:
            self._log("WRITE ERROR", str(e))
            self._set_status("Upload failed.")

    # --------------- Driver selection ---------------
    def pick_driver(self):
        path = filedialog.askopenfilename(title="Select custom driver",
                                          filetypes=[("Binary", "*.bin *.drv *.fw *.img"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.driver_bytes = bytes_from_file(path)
            self.driver_path = path
            self._log("Driver", f"Selected: {os.path.basename(path)} ({len(self.driver_bytes)} bytes)")
            self._set_status("Driver selected.")
        except Exception as e:
            messagebox.showerror("Driver error", str(e))

    # --------------- Training (sklearn + Orange3) ---------------
    def train_model_dialog(self):
        good_paths = filedialog.askopenfilenames(title="Select GOOD baseline files")
        if not good_paths:
            return
        bad_paths = filedialog.askopenfilenames(title="Select BAD baseline files")
        if not bad_paths:
            return

        self._set_status("Extracting features...")
        self._pulse_progress(20, 10)

        Xg, yg = extract_features_from_files(good_paths, 1)
        Xb, yb = extract_features_from_files(bad_paths, 0)
        X = np.vstack([Xg, Xb])
        y = np.concatenate([yg, yb])

        if X.size == 0:
            messagebox.showerror("Data error", "No valid baseline files.")
            return

        pipe = Pipeline(steps=[
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(
                n_estimators=300, n_jobs=-1, random_state=42, class_weight="balanced"
            ))
        ])

        self._set_status("Cross-validating (sklearn)...")
        self._pulse_progress(30, 12)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
        y_pred  = (y_proba[:, 1] >= 0.5).astype(int)

        acc = accuracy_score(y, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y, y_pred, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(y, y_proba[:, 1])
        except Exception:
            auc = float("nan")

        self._log("sklearn CV", f"ACC={acc:.3f}  PREC={prec:.3f}  REC={rec:.3f}  F1={f1:.3f}  AUC={auc:.3f}")

        # Fit final model
        pipe.fit(X, y)
        self.model = pipe
        self._set_status("Trained sklearn model.")

        # Orange3 (optional)
        if ORANGE_OK:
            try:
                self._set_status("Evaluating with Orange3...")
                self._pulse_progress(20, 12)
                domain = Orange.data.Domain(
                    [Orange.data.ContinuousVariable.make(f"f{i}") for i in range(X.shape[1])],
                    Orange.data.DiscreteVariable.make("class", values=["bad", "good"])
                )
                orange_table = Orange.data.Table(domain, X, y)
                learners = [
                    Orange.classification.LogisticRegressionLearner(penalty="l2", solver="liblinear"),
                    Orange.classification.RandomForestLearner(n_estimators=300, random_state=42)
                ]
                res = Orange.evaluation.CrossValidation(orange_table, learners, k=5, stratified=True, random_state=42)
                ca = Orange.evaluation.CA(res)
                aucs = Orange.evaluation.AUC(res)
                for L, ca_i, auc_i in zip(learners, ca, aucs):
                    self._log("Orange CV", f"{L.__class__.__name__}: ACC={ca_i:.3f} AUC={auc_i:.3f}")
                self._set_status("Orange3 evaluation done.")
            except Exception as e:
                self._log("Orange Eval Error", str(e))

        messagebox.showinfo("Training complete", "Model trained. You can now Save/Load or run Compatibility check.")

    def save_model(self):
        if self.model is None:
            messagebox.showerror("No model", "Train or load a model first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".joblib", filetypes=[("Joblib", "*.joblib")])
        if not path:
            return
        dump(self.model, path)
        self._log("Model", f"Saved to {path}")
        self._set_status("Model saved.")

    def load_model(self):
        path = filedialog.askopenfilename(title="Load model", filetypes=[("Joblib", "*.joblib"), ("All", "*.*")])
        if not path:
            return
        try:
            self.model = load(path)
            self._log("Model", f"Loaded {path}")
            self._set_status("Model loaded.")
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    # --------------- Compatibility Check ---------------
    def check_compatibility(self):
        if self.model is None:
            messagebox.showerror("No model", "Train or load a model first.")
            return
        if not self.last_read_bytes:
            messagebox.showerror("No CPU code", "Read from CPU first.")
            return
        if not self.driver_bytes:
            messagebox.showerror("No driver selected", "Select a custom driver file first.")
            return

        self._set_status("Extracting features and computing compatibility...")
        self._pulse_progress(15, 10)

        fx_cpu = extract_features_from_bytes(self.last_read_bytes).reshape(1, -1)
        fx_drv = extract_features_from_bytes(self.driver_bytes).reshape(1, -1)

        # Model probability the CPU code is GOOD
        proba_good = self._predict_good_prob(fx_cpu)

        # Cosine similarity between CPU and driver features
        sim = float(cosine_similarity(fx_cpu, fx_drv)[0, 0])

        # Simple calibrated fusion: 70% model prob, 30% cosine similarity
        compat_score = 0.7 * proba_good + 0.3 * sim
        verdict = "COMPATIBLE ✅" if compat_score >= 0.6 else "NOT COMPATIBLE ❌"

        drv_name = os.path.basename(self.driver_path) if self.driver_path else "N/A"
        self._log("Driver Selected", drv_name)
        self._log("CPU→Model Good Prob", f"{proba_good:.3f}")
        self._log("CPU↔Driver Cosine", f"{sim:.3f}")
        self._log("Compatibility Score", f"{compat_score:.3f}")
        self._log("Verdict", verdict)
        self._set_status(f"{verdict} (score {compat_score:.3f})")

        messagebox.showinfo("Compatibility Result",
                            f"Driver: {drv_name}\n"
                            f"Model(GOOD) prob: {proba_good:.3f}\n"
                            f"Cosine similarity: {sim:.3f}\n"
                            f"Compatibility score: {compat_score:.3f}\n\n"
                            f"{verdict}")

    def _predict_good_prob(self, X1xN):
        if hasattr(self.model, "predict_proba"):
            return float(self.model.predict_proba(X1xN)[0, 1])
        # fallback: 1.0 for class 1, 0.0 for class 0
        yhat = int(self.model.predict(X1xN)[0])
        return float(yhat)

    # --------------- Small helper ---------------
    def _ask_size(self, title, default="4096"):
        dlg = tk.Toplevel(self.root)
        dlg.title(title)
        dlg.resizable(False, False)
        ttk.Label(dlg, text=title).pack(padx=10, pady=8)
        var = tk.StringVar(value=default)
        entry = ttk.Entry(dlg, textvariable=var, width=18)
        entry.pack(padx=10)
        entry.focus_set()

        ans = {"value": None}
        def ok():
            ans["value"] = var.get()
            dlg.destroy()
        def cancel():
            ans["value"] = None
            dlg.destroy()
        btns = ttk.Frame(dlg)
        btns.pack(pady=8)
        ttk.Button(btns, text="OK", command=ok).pack(side="left", padx=4)
        ttk.Button(btns, text="Cancel", command=cancel).pack(side="left", padx=4)
        dlg.grab_set()
        dlg.wait_window()
        return ans["value"]

# ===================== Run =====================
if __name__ == "__main__":
    root = tk.Tk()
    app = AioDriverApp(root)
    root.mainloop()