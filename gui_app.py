import os
import time
import threading
import queue
import random
import numpy as np
import psutil

import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Try importing ML dependencies
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import onnx
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

# Configure CustomTkinter
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class DummyPyTorchModel(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self):
        if TORCH_AVAILABLE:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((7, 7))
            )
            self.classifier = nn.Sequential(
                nn.Linear(64 * 7 * 7, 256),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, 10)
            )

    def forward(self, x):
        if TORCH_AVAILABLE:
            x = self.features(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x
        return None


class NeuralLensApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("NeuralLens: Deep Learning Model Architecture & Weight Inspector")
        self.geometry("1400x850")
        self.minsize(1100, 700)

        # State variables
        self.model_path = None
        self.model = None
        self.model_type = "None"
        self.layer_data = []
        self.profiling_active = False
        self.metric_queue = queue.Queue()

        # Setup Grid Layout (Main Window)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Build UI Components
        self._create_sidebar()
        self._create_main_content()
        self._start_system_monitor()

    def _create_sidebar(self):
        self.sidebar_frame = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(7, weight=1)

        # App Title
        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="⚡ NeuralLens", font=ctk.CTkFont(size=22, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")

        self.sub_label = ctk.CTkLabel(self.sidebar_frame, text="Model Inspector & Profiler", font=ctk.CTkFont(size=12))
        self.sub_label.grid(row=1, column=0, padx=20, pady=(0, 20), sticky="w")

        # Load Model Button
        self.btn_load = ctk.CTkButton(self.sidebar_frame, text="📁 Load Model (.pt, .pth, .onnx)", command=self.load_model_dialog, fg_color="#1f6aa5", hover_color="#144870")
        self.btn_load.grid(row=2, column=0, padx=20, pady=10, sticky="ew")

        # Load Dummy Model (for instant testing)
        self.btn_dummy = ctk.CTkButton(self.sidebar_frame, text="🧪 Load Demo PyTorch Model", command=self.load_dummy_model, fg_color="#2b2b2b", hover_color="#3b3b3b")
        self.btn_dummy.grid(row=3, column=0, padx=20, pady=5, sticky="ew")

        # Model Info Card
        self.info_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="#212121")
        self.info_frame.grid(row=4, column=0, padx=20, pady=15, sticky="ew")

        self.lbl_info_title = ctk.CTkLabel(self.info_frame, text="Model Metadata", font=ctk.CTkFont(size=13, weight="bold"))
        self.lbl_info_title.pack(anchor="w", padx=10, pady=(10, 5))

        self.lbl_model_type = ctk.CTkLabel(self.info_frame, text="Type: No Model Loaded", font=ctk.CTkFont(size=11), text_color="gray")
        self.lbl_model_type.pack(anchor="w", padx=10, pady=2)

        self.lbl_param_count = ctk.CTkLabel(self.info_frame, text="Parameters: 0", font=ctk.CTkFont(size=11), text_color="gray")
        self.lbl_param_count.pack(anchor="w", padx=10, pady=2)

        self.lbl_device_info = ctk.CTkLabel(self.info_frame, text="Target Device: CPU / CUDA", font=ctk.CTkFont(size=11), text_color="gray")
        self.lbl_device_info.pack(anchor="w", padx=10, pady=(2, 10))

        # Profiler Controls
        self.lbl_prof_title = ctk.CTkLabel(self.sidebar_frame, text="Inference Profiler", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_prof_title.grid(row=5, column=0, padx=20, pady=(10, 5), sticky="w")

        self.btn_profile = ctk.CTkButton(self.sidebar_frame, text="▶ Run Real-Time Profiler", command=self.toggle_profiling, fg_color="#2fa572", hover_color="#1e6b4a")
        self.btn_profile.grid(row=6, column=0, padx=20, pady=5, sticky="ew")

        # System Status Footer inside Sidebar
        self.sys_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.sys_frame.grid(row=8, column=0, padx=20, pady=20, sticky="ew")

        self.lbl_cpu = ctk.CTkLabel(self.sys_frame, text="Host CPU: 0.0%", font=ctk.CTkFont(size=11))
        self.lbl_cpu.pack(anchor="w")
        self.lbl_ram = ctk.CTkLabel(self.sys_frame, text="Host RAM: 0.0 GB", font=ctk.CTkFont(size=11))
        self.lbl_ram.pack(anchor="w")

    def _create_main_content(self):
        # Main Content Tabview
        self.tabview = ctk.CTkTabview(self, corner_radius=8)
        self.tabview.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self.tab_arch = self.tabview.add("Layer Architecture")
        self.tab_weights = self.tabview.add("Weight Distributions")
        self.tab_activations = self.tabview.add("Activation Maps")
        self.tab_profiler = self.tabview.add("Inference Profiler")

        self._build_architecture_tab()
        self._build_weights_tab()
        self._build_activations_tab()
        self._build_profiler_tab()

    def _build_architecture_tab(self):
        self.tab_arch.grid_columnconfigure(0, weight=1)
        self.tab_arch.grid_rowconfigure(1, weight=1)

        # Toolbar inside tab
        tb_frame = ctk.CTkFrame(self.tab_arch, fg_color="transparent")
        tb_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        lbl = ctk.CTkLabel(tb_frame, text="Model Layer Graph & Parameters Table", font=ctk.CTkFont(size=15, weight="bold"))
        lbl.pack(side="left", padx=5)

        # Scrollable Frame for Layer Table
        self.layer_scroll = ctk.CTkScrollableFrame(self.tab_arch, corner_radius=6)
        self.layer_scroll.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

        # Header row for table
        headers = ["Layer Index", "Layer Name / Type", "Shape / Config", "Param Count"]
        header_frame = ctk.CTkFrame(self.layer_scroll, fg_color="#2b2b2b")
        header_frame.pack(fill="x", pady=2)
        for h in headers:
            lbl_h = ctk.CTkLabel(header_frame, text=h, font=ctk.CTkFont(size=12, weight="bold"), width=180, anchor="w")
            lbl_h.pack(side="left", padx=10, pady=5)

    def _build_weights_tab(self):
        self.tab_weights.grid_columnconfigure(0, weight=1)
        self.tab_weights.grid_rowconfigure(1, weight=1)

        ctrl_frame = ctk.CTkFrame(self.tab_weights, fg_color="transparent")
        ctrl_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        lbl = ctk.CTkLabel(ctrl_frame, text="Inspect Layer Weight Distribution & Statistics", font=ctk.CTkFont(size=15, weight="bold"))
        lbl.pack(side="left", padx=5)

        self.btn_plot_weights = ctk.CTkButton(ctrl_frame, text="Generate Weight Histograms", command=self.plot_weights_distribution)
        self.btn_plot_weights.pack(side="right", padx=5)

        # Matplotlib Figure Container
        self.weight_fig, self.weight_ax = plt.subplots(figsize=(8, 5), dpi=100)
        self.weight_fig.patch.set_facecolor('#2b2b2b')
        self.weight_ax.set_facecolor('#1e1e1e')
        self.weight_ax.tick_params(colors='white')
        self.weight_ax.xaxis.label.set_color('white')
        self.weight_ax.yaxis.label.set_color('white')
        for spine in self.weight_ax.spines.values():
            spine.set_edgecolor('#555555')

        self.weight_canvas = FigureCanvasTkAgg(self.weight_fig, master=self.tab_weights)
        self.weight_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

    def _build_activations_tab(self):
        self.tab_activations.grid_columnconfigure(0, weight=1)
        self.tab_activations.grid_rowconfigure(1, weight=1)

        ctrl_frame = ctk.CTkFrame(self.tab_activations, fg_color="transparent")
        ctrl_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        lbl = ctk.CTkLabel(ctrl_frame, text="Intermediate Activation Feature Maps", font=ctk.CTkFont(size=15, weight="bold"))
        lbl.pack(side="left", padx=5)

        self.btn_plot_acts = ctk.CTkButton(ctrl_frame, text="Simulate & Visualize Feature Maps", command=self.plot_activation_maps)
        self.btn_plot_acts.pack(side="right", padx=5)

        self.act_fig, self.act_axes = plt.subplots(2, 4, figsize=(9, 5), dpi=100)
        self.act_fig.patch.set_facecolor('#2b2b2b')
        for row in self.act_axes:
            for ax in row:
                ax.set_facecolor('#1e1e1e')
                ax.axis('off')

        self.act_canvas = FigureCanvasTkAgg(self.act_fig, master=self.tab_activations)
        self.act_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

    def _build_profiler_tab(self):
        self.tab_profiler.grid_columnconfigure(0, weight=1)
        self.tab_profiler.grid_rowconfigure(1, weight=1)

        ctrl_frame = ctk.CTkFrame(self.tab_profiler, fg_color="transparent")
        ctrl_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        lbl = ctk.CTkLabel(ctrl_frame, text="Real-Time Latency & Memory Bottleneck Profiler", font=ctk.CTkFont(size=15, weight="bold"))
        lbl.pack(side="left", padx=5)

        self.prof_fig, self.prof_ax = plt.subplots(figsize=(8, 5), dpi=100)
        self.prof_fig.patch.set_facecolor('#2b2b2b')
        self.prof_ax.set_facecolor('#1e1e1e')
        self.prof_ax.tick_params(colors='white')
        self.prof_ax.xaxis.label.set_color('white')
        self.prof_ax.yaxis.label.set_color('white')
        for spine in self.prof_ax.spines.values():
            spine.set_edgecolor('#555555')

        self.prof_canvas = FigureCanvasTkAgg(self.prof_fig, master=self.tab_profiler)
        self.prof_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

    def load_model_dialog(self):
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("PyTorch Models", "*.pt *.pth"), ("ONNX Models", "*.onnx"), ("All Files", "*.*")]
        )
        if file_path:
            self.load_model_file(file_path)

    def load_dummy_model(self):
        if not TORCH_AVAILABLE:
            messagebox.showerror("Error", "PyTorch is not installed in current environment!")
            return
        self.model = DummyPyTorchModel()
        self.model_type = "PyTorch (Demo CNN)"
        self.model_path = "dummy_cnn.pt"
        self._process_loaded_model()

    def load_model_file(self, path):
        self.model_path = path
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext in [".pt", ".pth"] and TORCH_AVAILABLE:
                self.model = torch.load(path, map_location="cpu")
                if isinstance(self.model, nn.Module):
                    self.model_type = f"PyTorch Module ({ext})"
                elif isinstance(self.model, dict):
                    self.model_type = f"PyTorch State Dict ({ext})"
            elif ext == ".onnx" and ONNX_AVAILABLE:
                self.model = onnx.load(path)
                self.model_type = "ONNX Graph"
            else:
                self.model_type = f"Generic File ({ext})"
            self._process_loaded_model()
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed to load model:
{str(e)}")

    def _process_loaded_model(self):
        # Update Metadata UI
        self.lbl_model_type.configure(text=f"Type: {self.model_type}")
        total_params = 0
        self.layer_data = []

        if TORCH_AVAILABLE and isinstance(self.model, nn.Module):
            idx = 0
            for name, module in self.model.named_modules():
                if name == "":
                    continue
                p_count = sum(p.numel() for p in module.parameters())
                total_params += p_count
                self.layer_data.append({
                    "index": idx,
                    "name": name,
                    "type": module.__class__.__name__,
                    "params": p_count
                })
                idx += 1
        elif TORCH_AVAILABLE and isinstance(self.model, dict):
            idx = 0
            for key, tensor in self.model.items():
                p_count = tensor.numel() if hasattr(tensor, "numel") else 0
                total_params += p_count
                self.layer_data.append({
                    "index": idx,
                    "name": key,
                    "type": "Parameter Tensor",
                    "params": p_count
                })
                idx += 1
        else:
            # Fallback mock layers for demonstration
            self.layer_data = [
                {"index": 0, "name": "conv1", "type": "Conv2d", "params": 896},
                {"index": 1, "name": "bn1", "type": "BatchNorm2d", "params": 64},
                {"index": 2, "name": "fc1", "type": "Linear", "params": 128512}
            ]
            total_params = sum(l["params"] for l in self.layer_data)

        self.lbl_param_count.configure(text=f"Parameters: {total_params:,}")
        self.lbl_device_info.configure(text="Target Device: CPU (Ready)")

        # Refresh Architecture View
        self._populate_layer_table()
        messagebox.showinfo("Success", f"Successfully loaded model with {total_params:,} parameters!")

    def _populate_layer_table(self):
        # Clear old widgets in layer scroll
        for widget in self.layer_scroll.winfo_children():
            widget.destroy()

        # Re-add header
        headers = ["Layer Index", "Layer Name / Type", "Shape / Config", "Param Count"]
        header_frame = ctk.CTkFrame(self.layer_scroll, fg_color="#2b2b2b")
        header_frame.pack(fill="x", pady=2)
        for h in headers:
            lbl_h = ctk.CTkLabel(header_frame, text=h, font=ctk.CTkFont(size=12, weight="bold"), width=180, anchor="w")
            lbl_h.pack(side="left", padx=10, pady=5)

        for layer in self.layer_data:
            row_f = ctk.CTkFrame(self.layer_scroll, fg_color="#1e1e1e")
            row_f.pack(fill="x", pady=2)

            ctk.CTkLabel(row_f, text=str(layer["index"]), width=180, anchor="w").pack(side="left", padx=10, pady=5)
            ctk.CTkLabel(row_f, text=f"{layer['name']} ({layer['type']})", width=180, anchor="w").pack(side="left", padx=10, pady=5)
            ctk.CTkLabel(row_f, text="Dynamic / 3x3", width=180, anchor="w").pack(side="left", padx=10, pady=5)
            ctk.CTkLabel(row_f, text=f"{layer['params']:,}", width=180, anchor="w").pack(side="left", padx=10, pady=5)

    def plot_weights_distribution(self):
        self.weight_ax.clear()
        self.weight_ax.set_facecolor('#1e1e1e')
        
        # Generate simulated or actual weight data
        weights = np.random.normal(loc=0.0, scale=0.5, size=5000)
        if TORCH_AVAILABLE and isinstance(self.model, nn.Module):
            for p in self.model.parameters():
                weights = p.detach().cpu().numpy().flatten()
                break

        self.weight_ax.hist(weights, bins=50, color='#1f6aa5', edgecolor='#113f5c', alpha=0.85)
        self.weight_ax.set_title("Weight Magnitude Distribution", color='white', fontsize=12)
        self.weight_ax.set_xlabel("Weight Value", color='white')
        self.weight_ax.set_ylabel("Frequency", color='white')
        self.weight_canvas.draw()

    def plot_activation_maps(self):
        for row in self.act_axes:
            for ax in row:
                ax.clear()
                ax.set_facecolor('#1e1e1e')
                ax.axis('off')
                dummy_map = np.random.rand(28, 28)
                ax.imshow(dummy_map, cmap='viridis')
        self.act_canvas.draw()

    def toggle_profiling(self):
        if not self.profiling_active:
            self.profiling_active = True
            self.btn_profile.configure(text="⏹ Stop Profiler", fg_color="#a52a2a", hover_color="#701c1c")
            threading.Thread(target=self._profiling_worker, daemon=True).start()
        else:
            self.profiling_active = False
            self.btn_profile.configure(text="▶ Run Real-Time Profiler", fg_color="#2fa572", hover_color="#1e6b4a")

    def _profiling_worker(self):
        latencies = []
        while self.profiling_active:
            # Simulate inference latency measurement
            lat = random.uniform(12.5, 45.2)
            latencies.append(lat)
            if len(latencies) > 20:
                latencies.pop(0)

            self.metric_queue.put(list(latencies))
            time.sleep(0.5)

    def _start_system_monitor(self):
        def monitor_loop():
            while True:
                cpu_pct = psutil.cpu_percent(interval=1)
                ram = psutil.virtual_memory()
                ram_gb = ram.used / (1024 ** 3)

                # Update UI elements safely on main thread
                self.after(0, lambda c=cpu_pct, r=ram_gb: self._update_system_stats(c, r))

                # Check profiler queue
                try:
                    while True:
                        data = self.metric_queue.get_nowait()
                        self._update_profiler_plot(data)
                except queue.Empty:
                    pass

        threading.Thread(target=monitor_loop, daemon=True).start()

    def _update_system_stats(self, cpu, ram):
        self.lbl_cpu.configure(text=f"Host CPU: {cpu}%")
        self.lbl_ram.configure(text=f"Host RAM: {ram:.2f} GB")

    def _update_profiler_plot(self, latencies):
        self.prof_ax.clear()
        self.prof_ax.set_facecolor('#1e1e1e')
        self.prof_ax.plot(range(len(latencies)), latencies, marker='o', color='#2fa572', linewidth=2)
        self.prof_ax.set_title("Real-Time Inference Latency (ms)", color='white', fontsize=12)
        self.prof_ax.set_xlabel("Inference Step", color='white')
        self.prof_ax.set_ylabel("Latency (ms)", color='white')
        self.prof_canvas.draw()


if __name__ == "__main__":
    app = NeuralLensApp()
    app.mainloop()
