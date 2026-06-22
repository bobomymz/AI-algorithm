import tkinter as tk
import math
import random
import csv
import io
from tkinter import ttk, messagebox, simpledialog, filedialog

try:
    import matplotlib
    matplotlib.use('TkAgg')
    # ---------- 新增：修复中文显示 ----------
    matplotlib.rcParams['font.sans-serif'] = [
        'Microsoft YaHei',      # Windows
        'SimHei',               # Windows 备选
        'Heiti SC',             # macOS
        'Arial Unicode MS',     # macOS 备选
        'WenQuanYi Micro Hei',  # Linux
        'Noto Sans CJK SC',     # Linux 备选
        'sans-serif'            # 兜底
    ]
    matplotlib.rcParams['axes.unicode_minus'] = False  # 修复负号显示
    # -----------------------------------
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False


class NeuralNetwork:
    def __init__(self, input_size, hidden_layers, output_size):
        self.weights = []
        self.biases = []
        self.activations = [[0.0] * input_size]

        prev_size = input_size
        for size in hidden_layers:
            self.weights.append(self._init_weights(prev_size, size))
            self.biases.append([0.0] * size)
            self.activations.append([0.0] * size)
            prev_size = size

        self.weights.append(self._init_weights(prev_size, output_size))
        self.biases.append([0.0] * output_size)
        self.activations.append([0.0] * output_size)
        self.layers = [input_size] + hidden_layers + [output_size]

    def _init_weights(self, input_size, output_size):
        return [[random.gauss(0, math.sqrt(2 / (input_size + output_size)))
                 for _ in range(output_size)] for _ in range(input_size)]

    def sigmoid(self, x):
        return 1.0 / (1.0 + math.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def feedforward(self, inputs):
        current = inputs
        self.activations = [inputs]
        for i in range(len(self.weights)):
            layer_output = []
            for j in range(len(self.weights[i][0])):
                s = self.biases[i][j]
                for k in range(len(current)):
                    s += current[k] * self.weights[i][k][j]
                layer_output.append(self.sigmoid(s))
            current = layer_output
            self.activations.append(current)
        return current

    def train(self, inputs, targets, learning_rate=0.1):
        outputs = self.feedforward(inputs)
        errors = [targets[i] - outputs[i] for i in range(len(targets))]
        deltas = [errors[i] * self.sigmoid_derivative(outputs[i]) for i in range(len(outputs))]

        for i in range(len(self.weights) - 1, -1, -1):
            for j in range(len(self.weights[i])):
                for k in range(len(self.weights[i][j])):
                    self.weights[i][j][k] += learning_rate * deltas[k] * self.activations[i][j]
            for k in range(len(self.biases[i])):
                self.biases[i][k] += learning_rate * deltas[k]
            if i > 0:
                next_errors = [0.0] * len(self.activations[i])
                for j in range(len(self.activations[i])):
                    err = 0.0
                    for k in range(len(deltas)):
                        err += self.weights[i][j][k] * deltas[k]
                    next_errors[j] = err
                deltas = [next_errors[j] * self.sigmoid_derivative(self.activations[i][j])
                          for j in range(len(self.activations[i]))]
        return sum(e * e for e in errors) / len(errors)


class DataPointDialog(simpledialog.Dialog):
    def __init__(self, parent, title, input_size, output_size, data_point=None):
        self.input_size = input_size
        self.output_size = output_size
        self.data_point = data_point
        super().__init__(parent, title)

    def body(self, master):
        tk.Label(master, text="输入值:").grid(row=0, column=0, sticky="w")
        self.input_entries = []
        for i in range(self.input_size):
            entry = tk.Entry(master, width=8)
            entry.grid(row=0, column=i + 1, padx=2, pady=2)
            self.input_entries.append(entry)

        tk.Label(master, text="目标值（0/1）:").grid(row=1, column=0, sticky="w")
        self.output_entries = []
        for i in range(self.output_size):
            entry = tk.Entry(master, width=8)
            entry.grid(row=1, column=i + 1, padx=2, pady=2)
            self.output_entries.append(entry)

        if self.data_point:
            inputs, outputs = self.data_point
            for i, val in enumerate(inputs):
                self.input_entries[i].insert(0, str(val))
            for i, val in enumerate(outputs):
                self.output_entries[i].insert(0, str(val))
        return self.input_entries[0]

    def validate(self):
        try:
            inputs = [float(entry.get()) for entry in self.input_entries]
            outputs = [float(entry.get()) for entry in self.output_entries]
            self.result = (inputs, outputs)
            return True
        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字")
            return False


class NeuralNetworkVisualizer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("神经网络可视化工具")
        self.geometry("1280x750")
        self.configure(bg="#f0f0f0")

        self.nn = None
        self.training_data = []
        self.current_epoch = 0
        self.max_epochs = 1000
        self.learning_rate = 0.1
        self.error_history = []
        self.data_colors = ["#FF5252", "#FFC107", "#448AFF", "#4CAF50"]

        # 3D 绘图状态
        self._fig_3d = None
        self._ax_3d = None
        self._canvas_3d = None
        self._showing_3d = False

        self.create_widgets()

    # ==================== 界面搭建 ====================
    def create_widgets(self):
        control_frame = tk.Frame(self, bg="#e0e0e0", padx=10, pady=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        # ---- 神经网络配置 ----
        config_frame = tk.LabelFrame(control_frame, text="神经网络配置", bg="#e0e0e0", padx=5, pady=5)
        config_frame.pack(fill=tk.X, pady=5)

        tk.Label(config_frame, text="输入层:", bg="#e0e0e0").grid(row=0, column=0, sticky="w")
        self.input_size = tk.IntVar(value=2)
        tk.Entry(config_frame, textvariable=self.input_size, width=10).grid(row=0, column=1, sticky="e")

        tk.Label(config_frame, text="隐藏层（用','隔开每层节点）:", bg="#e0e0e0").grid(row=1, column=0, sticky="w")
        self.hidden_layers = tk.StringVar(value="4,3")
        tk.Entry(config_frame, textvariable=self.hidden_layers, width=10).grid(row=1, column=1, sticky="e")

        tk.Label(config_frame, text="输出层:", bg="#e0e0e0").grid(row=2, column=0, sticky="w")
        self.output_size = tk.IntVar(value=1)
        tk.Entry(config_frame, textvariable=self.output_size, width=10).grid(row=2, column=1, sticky="e")

        tk.Button(config_frame, text="创建网络", command=self.create_network,
                  bg="#4CAF50", fg="white").grid(row=3, column=0, columnspan=2, pady=5)

        # ---- 数据管理 ----
        data_frame = tk.LabelFrame(control_frame, text="数据管理", bg="#e0e0e0", padx=5, pady=5)
        data_frame.pack(fill=tk.X, pady=5)

        list_frame = tk.Frame(data_frame, bg="#e0e0e0")
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        tk.Label(list_frame, text="数据点列表", bg="#e0e0e0", font=("Arial", 10, "bold")).pack(anchor="w")

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.data_listbox = tk.Listbox(list_frame, width=25, height=8,
                                       yscrollcommand=scrollbar.set, bg="white")
        self.data_listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        scrollbar.config(command=self.data_listbox.yview)

        btn_frame = tk.Frame(data_frame, bg="#e0e0e0")
        btn_frame.pack(fill=tk.X, pady=5)

        buttons = [
            ("添加数据", self.add_data_point, "#9C27B0"),
            ("编辑数据", self.edit_data_point, "#3F51B5"),
            ("删除数据", self.delete_data_point, "#F44336"),
            ("清除数据", self.clear_data, "#FF5722"),
            ("示例(XOR)", self.add_xor_samples, "#607D8B"),
        ]
        for col, (text, cmd, color) in enumerate(buttons):
            tk.Button(btn_frame, text=text, command=cmd, bg=color,
                      fg="white", width=10).grid(row=0, column=col, padx=2, pady=2, sticky="ew")

        tk.Button(btn_frame, text="导入CSV", command=self.load_csv,
                  bg="#00BCD4", fg="white", width=10).grid(row=1, column=0, columnspan=2, padx=2, pady=2, sticky="ew")
        tk.Button(btn_frame, text="粘贴数据", command=self.paste_from_clipboard,
                  bg="#795548", fg="white", width=10).grid(row=1, column=2, columnspan=3, padx=2, pady=2, sticky="ew")

        self.data_stats = tk.StringVar(value="数据点: 0")
        tk.Label(data_frame, textvariable=self.data_stats, bg="#e0e0e0",
                 font=("Arial", 9)).pack(anchor="w", pady=(0, 5))

        # ---- 训练参数 ----
        train_frame = tk.LabelFrame(control_frame, text="训练参数", bg="#e0e0e0", padx=5, pady=5)
        train_frame.pack(fill=tk.X, pady=5)

        tk.Label(train_frame, text="学习率（建议从低到高调）:", bg="#e0e0e0").grid(row=0, column=0, sticky="w")
        self.lr_var = tk.DoubleVar(value=0.26)
        tk.Scale(train_frame, variable=self.lr_var, from_=0.01, to=1.0, resolution=0.01,
                 orient=tk.HORIZONTAL, length=150, bg="#e0e0e0").grid(row=0, column=1)

        tk.Label(train_frame, text="训练次数（可以重复训练）:", bg="#e0e0e0").grid(row=1, column=0, sticky="w")
        self.epochs_var = tk.IntVar(value=2000)
        tk.Entry(train_frame, textvariable=self.epochs_var, width=10).grid(row=1, column=1, sticky="e")

        tk.Button(train_frame, text="训练网络", command=self.train_network,
                  bg="#2196F3", fg="white").grid(row=2, column=0, columnspan=2, pady=5)
        tk.Button(train_frame, text="重置网络", command=self.reset_network,
                  bg="#FF9800", fg="white").grid(row=3, column=0, columnspan=2, pady=5)

        # ---- 用户测试 ----
        test_frame = tk.LabelFrame(control_frame, text="用户测试", bg="#e0e0e0", padx=5, pady=5)
        test_frame.pack(fill=tk.X, pady=5)

        tk.Label(test_frame, text="测试输入:", bg="#e0e0e0").grid(row=0, column=0, sticky="w", pady=5)
        self.test_input_var = tk.StringVar(value="0, 0")
        self.test_input_entry = tk.Entry(test_frame, textvariable=self.test_input_var, width=20)
        self.test_input_entry.grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        tk.Button(test_frame, text="运行测试", command=self.run_test,
                  bg="#9C27B0", fg="white").grid(row=1, column=0, columnspan=2, pady=5)

        result_frame = tk.Frame(test_frame, bg="#e0e0e0")
        result_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=5)
        tk.Label(result_frame, text="测试结果:", bg="#e0e0e0").pack(side=tk.LEFT, padx=(0, 5))
        self.test_result_var = tk.StringVar(value="等待测试...")
        self.test_result_label = tk.Label(result_frame, textvariable=self.test_result_var,
                                          bg="white", relief=tk.SUNKEN, width=15)
        self.test_result_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(test_frame, text="激活值:", bg="#e0e0e0").grid(row=3, column=0, sticky="w", pady=5)
        self.activation_canvas = tk.Canvas(test_frame, height=100, bg="white",
                                           highlightthickness=1, highlightbackground="#BDBDBD")
        self.activation_canvas.grid(row=4, column=0, columnspan=2, sticky="ew", pady=5)

        # ---- 可视化区域（右侧） ----
        vis_frame = tk.Frame(self, bg="white")
        vis_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 网络结构画布（左侧）
        self.canvas = tk.Canvas(vis_frame, bg="white", width=800, height=700)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 3D 数据点区域（右侧，仅 3 维输入时显示）
        self.plot_frame_3d = tk.Frame(vis_frame, bg="white", width=360)
        self.plot_frame_3d.pack_propagate(False)  # 保持宽度不变

        tk.Label(self.plot_frame_3d, text="训练数据点 (3D) — 可拖拽旋转",
                 bg="white", font=("Arial", 10, "bold"), fg="#333").pack(pady=(5, 0))

        if MATPLOTLIB_OK:
            self._fig_3d = Figure(figsize=(4, 4), dpi=90)
            self._ax_3d = self._fig_3d.add_subplot(111, projection='3d')
            self._canvas_3d = FigureCanvasTkAgg(self._fig_3d, master=self.plot_frame_3d)
            self._canvas_3d.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        else:
            tk.Label(self.plot_frame_3d, text="请安装 matplotlib：\npip install matplotlib",
                     bg="white", fg="#999").pack(expand=True)

        # 状态栏
        self.status = tk.StringVar(value="准备就绪")
        status_bar = tk.Label(result_frame, textvariable=self.status, bd=1,
                              relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ==================== 网络创建 ====================
    def create_network(self):
        try:
            input_size = self.input_size.get()
            hidden_layers = [int(x) for x in self.hidden_layers.get().split(",")]
            output_size = self.output_size.get()
            if input_size <= 0 or output_size <= 0:
                raise ValueError("输入层和输出层大小必须大于0")
            for size in hidden_layers:
                if size <= 0:
                    raise ValueError("隐藏层大小必须大于0")

            self.nn = NeuralNetwork(input_size, hidden_layers, output_size)
            self.current_epoch = 0
            self.error_history = []
            self.update_data_list()
            self.visualize_network()
            messagebox.showinfo("提示",
                f"创建了神经网络: 输入层={input_size}, 隐藏层={hidden_layers}, 输出层={output_size}")
        except Exception as e:
            messagebox.showerror("错误", f"创建网络时出错: {str(e)}")

    # ==================== 核心可视化 ====================
    def visualize_network(self):
        if self.nn is None:
            return
        self.canvas.delete("all")
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        self.canvas.create_text(width // 2, 20, text="神经网络结构可视化",
                                font=("Arial", 16, "bold"), fill="#333")

        max_layer_size = max(self.nn.layers)
        layer_count = len(self.nn.layers)
        neuron_radius = 20
        layer_spacing = (width - 100) / max(1, layer_count - 1)
        vertical_spacing = (height - 150) / max(1, max_layer_size)

        # 绘制神经元 + 连接
        for layer_idx, layer_size in enumerate(self.nn.layers):
            x = 50 + layer_idx * layer_spacing
            y_offset = (height - (layer_size - 1) * vertical_spacing) / 2

            for neuron_idx in range(layer_size):
                y = y_offset + neuron_idx * vertical_spacing
                self.canvas.create_oval(x - neuron_radius, y - neuron_radius,
                                        x + neuron_radius, y + neuron_radius,
                                        fill="#64B5F6", outline="#1976D2", width=2)

                if layer_idx > 0: 
                    self.canvas.create_text(x, y + neuron_radius,
                                            text=f"{self.nn.biases[layer_idx - 1][neuron_idx]:.2f}",
                                            font=("Arial", 12), fill="#000000")
                if (layer_idx >= 0 and hasattr(self.nn, 'activations')
                        and layer_idx < len(self.nn.activations)):
                    act_val = self.nn.activations[layer_idx][neuron_idx]
                    self.canvas.create_text(x, y, text=f"{act_val:.2f}",
                                            font=("Arial", 8), fill="#333")

            if layer_idx < layer_count - 1:
                next_layer_size = self.nn.layers[layer_idx + 1]
                next_x = 50 + (layer_idx + 1) * layer_spacing
                next_y_offset = (height - (next_layer_size - 1) * vertical_spacing) / 2

                for i in range(layer_size):
                    for j in range(next_layer_size):
                        start_y = y_offset + i * vertical_spacing
                        end_y = next_y_offset + j * vertical_spacing
                        weight = self.nn.weights[layer_idx][i][j]
                        color = "#E91E63" if weight < 0 else "#4CAF50"
                        width_val = min(3, abs(weight) * 2) + 0.5
                        self.canvas.create_line(x + neuron_radius, start_y,
                                                next_x - neuron_radius, end_y,
                                                fill=color, width=width_val)

        # 图例
        self.canvas.create_text(100, height - 80, text="激活值", fill="#333")
        self.canvas.create_text(100, height - 60, text="偏置", fill="#000000")
        self.canvas.create_text(100, height - 40, text="正向权重", fill="#4CAF50")
        self.canvas.create_text(100, height - 20, text="负向权重", fill="#E91E63")

        if self.error_history:
            self.draw_error_chart()

        # 根据输入维度选择绘制方式
        if self.nn.layers[0] == 2 and self.training_data:
            self.draw_data_points_2d()
        elif self.nn.layers[0] == 3 and self.training_data:
            self.draw_data_points_3d()
        else:
            self._hide_3d_plot()

    # ==================== 2D 数据点 (tkinter Canvas) ====================
    def draw_data_points_2d(self):
        """在画布右下角绘制2D训练数据散点（原有逻辑）"""
        self._hide_3d_plot()

        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        data_area_size = min(200, width * 0.3)
        data_x = width - data_area_size - 20
        data_y = 50

        self.canvas.create_rectangle(data_x, data_y,
                                     data_x + data_area_size, data_y + data_area_size,
                                     fill="#F5F5F5", outline="#BDBDBD")
        self.canvas.create_text(data_x + data_area_size // 2, data_y - 15,
                                text="训练数据点 (2D)", font=("Arial", 10, "bold"))
        self.canvas.create_line(data_x + 10, data_y + data_area_size - 10,
                                data_x + data_area_size - 10, data_y + data_area_size - 10, arrow=tk.LAST)
        self.canvas.create_line(data_x + 10, data_y + data_area_size - 10,
                                data_x + 10, data_y + 10, arrow=tk.LAST)
        self.canvas.create_text(data_x + data_area_size - 5, data_y + data_area_size - 10,
                                text="X", anchor=tk.NE)
        self.canvas.create_text(data_x + 10, data_y + 5, text="Y", anchor=tk.NW)

        valid_points = []
        for inputs, _ in self.training_data:
            if len(inputs) != 2: continue
            try:
                valid_points.append((float(inputs[0]), float(inputs[1])))
            except (ValueError, TypeError):
                continue

        if valid_points:
            x_vals = [p[0] for p in valid_points]
            y_vals = [p[1] for p in valid_points]
            min_x, max_x = min(x_vals), max(x_vals)
            min_y, max_y = min(y_vals), max(y_vals)
            x_range = max_x - min_x if max_x - min_x != 0 else 1.0
            y_range = max_y - min_y if max_y - min_y != 0 else 1.0
            if x_range == 0: min_x -= 0.5; max_x += 0.5; x_range = 1.0
            if y_range == 0: min_y -= 0.5; max_y += 0.5; y_range = 1.0
        else:
            min_x = max_x = min_y = max_y = 0
            min_x -= 1; max_x += 1; min_y -= 1; max_y += 1
            x_range = y_range = 2.0

        self.canvas.create_text(data_x + 10, data_y + data_area_size - 10,
                                text=f"{min_x:.1f}", anchor=tk.SW)
        self.canvas.create_text(data_x + data_area_size - 10, data_y + data_area_size - 10,
                                text=f"{max_x:.1f}", anchor=tk.SE)
        self.canvas.create_text(data_x + 10, data_y + 10, text=f"{max_y:.1f}", anchor=tk.NW)

        for i, (inputs, targets) in enumerate(self.training_data):
            if len(inputs) != 2: continue
            try:
                x_val, y_val = float(inputs[0]), float(inputs[1])
            except (ValueError, TypeError):
                continue
            x = data_x + 20 + ((x_val - min_x) / x_range) * (data_area_size - 40)
            y = data_y + data_area_size - 20 - ((y_val - min_y) / y_range) * (data_area_size - 40)

            if len(targets) >= 1:
                num_outputs = min(len(targets), 5)
                dot_size, dot_spacing = 3, 6
                start_x = x - (num_outputs - 1) * dot_spacing / 2
                for j in range(num_outputs):
                    try:
                        target_val = float(targets[j])
                        color_idx = min(int(target_val * (len(self.data_colors) - 1)),
                                        len(self.data_colors) - 1)
                        color = self.data_colors[color_idx]
                    except (ValueError, TypeError):
                        color = "#CCCCCC"
                    dot_x = start_x + j * dot_spacing
                    self.canvas.create_oval(dot_x - dot_size, y - dot_size,
                                            dot_x + dot_size, y + dot_size,
                                            fill=color, outline="#333", width=1)
            if len(self.training_data) < 20:
                self.canvas.create_text(x + 8, y - 8, text=f"#{i + 1}",
                                        font=("Arial", 8), anchor=tk.W)

        self.canvas.create_text(data_x + data_area_size // 2, data_y + data_area_size + 15,
                                text="输出值: 低", fill=self.data_colors[0])
        self.canvas.create_text(data_x + data_area_size // 2, data_y + data_area_size + 30,
                                text="输出值: 高", fill=self.data_colors[-1])

    # ==================== 3D 数据点 (Matplotlib) ====================
    def draw_data_points_3d(self):
        """使用 Matplotlib 绘制3D训练数据散点图（可旋转缩放）"""
        if not MATPLOTLIB_OK:
            self._hide_3d_plot()
            return
        if not self.training_data or self.nn.layers[0] != 3:
            self._hide_3d_plot()
            return

        # 显示 3D 区域
        if not self._showing_3d:
            self.plot_frame_3d.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
            self._showing_3d = True

        self._ax_3d.clear()

        # 按类别分组
        c0 = {'x': [], 'y': [], 'z': []}
        c1 = {'x': [], 'y': [], 'z': []}

        for inputs, targets in self.training_data:
            if len(inputs) != 3:
                continue
            try:
                x, y, z = float(inputs[0]), float(inputs[1]), float(inputs[2])
                t = float(targets[0]) if targets else 0
                if t >= 0.5:
                    c1['x'].append(x); c1['y'].append(y); c1['z'].append(z)
                else:
                    c0['x'].append(x); c0['y'].append(y); c0['z'].append(z)
            except (ValueError, TypeError):
                continue

        if c0['x']:
            self._ax_3d.scatter(c0['x'], c0['y'], c0['z'],
                                c='#FF5252', marker='o', s=60,
                                label='类别 0', edgecolors='#333', linewidth=0.5,
                                alpha=0.85)
        if c1['x']:
            self._ax_3d.scatter(c1['x'], c1['y'], c1['z'],
                                c='#448AFF', marker='^', s=60,
                                label='类别 1', edgecolors='#333', linewidth=0.5,
                                alpha=0.85)

        self._ax_3d.set_xlabel('$X_1$', fontsize=9)
        self._ax_3d.set_ylabel('$X_2$', fontsize=9)
        self._ax_3d.set_zlabel('$X_3$', fontsize=9)
        self._ax_3d.set_title(f'训练数据点 (3D) — {len(self.training_data)} 个样本',
                              fontsize=11, fontweight='bold')
        if c0['x'] or c1['x']:
            self._ax_3d.legend(fontsize=8, loc='upper right')

        self._canvas_3d.draw()

    def _hide_3d_plot(self):
        """隐藏 3D 绘图区域"""
        if self._showing_3d:
            self.plot_frame_3d.pack_forget()
            self._showing_3d = False

    # ==================== 误差曲线 ====================
    def draw_error_chart(self):
        if not self.error_history: return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        chart_height, chart_width = 150, 300
        chart_x = width - chart_width - 20
        chart_y = height - chart_height - 20

        self.canvas.create_rectangle(chart_x, chart_y,
                                     chart_x + chart_width, chart_y + chart_height,
                                     fill="#F5F5F5", outline="#BDBDBD")
        self.canvas.create_text(chart_x + chart_width // 2, chart_y - 15,
                                text="训练误差曲线", font=("Arial", 10, "bold"))
        self.canvas.create_line(chart_x + 10, chart_y + chart_height - 10,
                                chart_x + chart_width - 10, chart_y + chart_height - 10, arrow=tk.LAST)
        self.canvas.create_line(chart_x + 10, chart_y + chart_height - 10,
                                chart_x + 10, chart_y + 10, arrow=tk.LAST)
        self.canvas.create_text(chart_x + chart_width - 5, chart_y + chart_height - 10,
                                text="迭代", anchor=tk.NE)
        self.canvas.create_text(chart_x + 10, chart_y + 5, text="误差", anchor=tk.NW)

        max_error = max(self.error_history) if max(self.error_history) > 0 else 1
        points = []
        for i, error in enumerate(self.error_history):
            x = chart_x + 20 + (i / len(self.error_history)) * (chart_width - 40)
            y = chart_y + chart_height - 20 - (error / max_error) * (chart_height - 40)
            points.append((x, y))
        if len(points) > 1:
            self.canvas.create_line(points, fill="#2196F3", smooth=True, width=2)

        last_error = self.error_history[-1]
        self.canvas.create_text(chart_x + chart_width // 2, chart_y + 20,
                                text=f"当前误差: {last_error:.6f}",
                                font=("Arial", 10), fill="#E91E63")

    # ==================== 数据管理 ====================
    def update_data_list(self):
        self.data_listbox.delete(0, tk.END)
        for i, (inputs, outputs) in enumerate(self.training_data):
            input_str = ", ".join(f"{x:.2f}" for x in inputs)
            output_str = ", ".join(f"{y:.2f}" for y in outputs)
            self.data_listbox.insert(tk.END, f"#{i + 1}: [{input_str}] -> [{output_str}]")
        self.data_stats.set(f"数据点: {len(self.training_data)}")

    def add_data_point(self):
        if self.nn is None: messagebox.showerror("错误", "请先创建神经网络"); return
        dialog = DataPointDialog(self, "添加数据点", self.nn.layers[0], self.nn.layers[-1])
        if hasattr(dialog, 'result') and dialog.result:
            inputs, targets = dialog.result
            if len(inputs) != self.nn.layers[0]:
                messagebox.showerror("错误", f"输入维度应为{self.nn.layers[0]}，实际为{len(inputs)}"); return
            if len(targets) != self.nn.layers[-1]:
                messagebox.showerror("错误", f"输出维度应为{self.nn.layers[-1]}，实际为{len(targets)}"); return
            self.training_data.append(dialog.result)
            self.update_data_list()
            messagebox.showinfo("提示", f"添加了新的数据点: 输入={inputs}, 输出={targets}")
            self.visualize_network()

    def edit_data_point(self):
        if self.nn is None: messagebox.showerror("错误", "请先创建神经网络"); return
        selected = self.data_listbox.curselection()
        if not selected: messagebox.showwarning("警告", "请先选择一个数据点"); return
        index = selected[0]
        data_point = self.training_data[index]
        dialog = DataPointDialog(self, "编辑数据点", self.nn.layers[0], self.nn.layers[-1], data_point)
        if hasattr(dialog, 'result') and dialog.result:
            inputs, targets = dialog.result
            if len(inputs) != self.nn.layers[0]:
                messagebox.showerror("错误", f"输入维度应为{self.nn.layers[0]}，实际为{len(inputs)}"); return
            if len(targets) != self.nn.layers[-1]:
                messagebox.showerror("错误", f"输出维度应为{self.nn.layers[-1]}，实际为{len(targets)}"); return
            self.training_data[index] = dialog.result
            self.update_data_list()
            messagebox.showinfo("提示", f"更新了数据点 #{index + 1}")
            self.visualize_network()

    def delete_data_point(self):
        selected = self.data_listbox.curselection()
        if not selected: messagebox.showwarning("警告", "请先选择一个数据点"); return
        index = selected[0]
        self.training_data.pop(index)
        self.update_data_list()
        messagebox.showinfo("提示", f"删除了数据点 #{index + 1}")
        self.visualize_network()

    def clear_data(self):
        if messagebox.askyesno("确认", "确定要清除所有训练数据吗？"):
            self.training_data = []
            self.update_data_list()
            messagebox.showinfo("提示", "训练数据已清除")
            self.visualize_network()

    def add_xor_samples(self):
        if self.nn is None: messagebox.showerror("错误", "请先创建神经网络"); return
        if self.nn.layers[0] != 2 or self.nn.layers[-1] != 1:
            messagebox.showerror("错误", "XOR样本要求输入层=2, 输出层=1"); return
        for sample in [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])]:
            self.training_data.append(sample)
        self.update_data_list()
        messagebox.showinfo("提示", "已添加4个XOR样本数据")
        self.visualize_network()

    # ==================== CSV 导入 ====================
    def load_csv(self):
        if self.nn is None: messagebox.showerror("错误", "请先创建神经网络"); return
        filepath = filedialog.askopenfilename(
            title="选择CSV文件",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")]
        )
        if not filepath: return
        try:
            encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb18030', 'gb2312', 'latin-1']
            file_content = None
            used_encoding = None
            for enc in encodings:
                try:
                    with open(filepath, 'r', encoding=enc) as f:
                        file_content = f.read()
                    used_encoding = enc
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
            if file_content is None:
                messagebox.showerror("错误", "无法识别文件编码，请将文件另存为 UTF-8 格式后重试")
                return

            reader = csv.reader(io.StringIO(file_content))
            first_row = next(reader, None)
            if first_row is None:
                messagebox.showwarning("警告", "文件为空"); return

            has_header = False
            try:
                [float(x) for x in first_row]
            except ValueError:
                has_header = True

            new_data = []
            if not has_header:
                row = first_row
                if len(row) >= self.nn.layers[0] + self.nn.layers[-1]:
                    try:
                        inputs = [float(row[i]) for i in range(self.nn.layers[0])]
                        targets = [float(row[self.nn.layers[0] + i]) for i in range(self.nn.layers[-1])]
                        new_data.append((inputs, targets))
                    except ValueError:
                        pass

            for row in reader:
                if len(row) < self.nn.layers[0] + self.nn.layers[-1]:
                    continue
                try:
                    inputs = [float(row[i]) for i in range(self.nn.layers[0])]
                    targets = [float(row[self.nn.layers[0] + i]) for i in range(self.nn.layers[-1])]
                    new_data.append((inputs, targets))
                except ValueError:
                    continue

            if new_data:
                self.training_data = new_data
                self.update_data_list()
                self.visualize_network()
                messagebox.showinfo("成功", f"从CSV导入了 {len(new_data)} 个数据点\n（编码: {used_encoding}）")
            else:
                messagebox.showwarning("警告", "未能解析到有效数据，请检查格式")
        except Exception as e:
            messagebox.showerror("错误", f"读取文件失败: {str(e)}")

    # ==================== 剪贴板粘贴 ====================
    def paste_from_clipboard(self):
        if self.nn is None: messagebox.showerror("错误", "请先创建神经网络"); return
        dialog = tk.Toplevel(self)
        dialog.title("从剪贴板粘贴数据")
        dialog.geometry("500x400")
        dialog.configure(bg="#f5f5f5")
        dialog.transient(self)
        dialog.grab_set()

        tk.Label(dialog, text="请粘贴数据，每行一个样本，输入和输出用逗号或空格分隔：\n"
                 "示例：0, 0, 0\n　　　0, 1, 1",
                 bg="#f5f5f5", justify="left").pack(pady=5)

        text_frame = tk.Frame(dialog, bg="#f5f5f5")
        text_frame.pack(fill="both", expand=True, padx=10, pady=5)
        text_widget = tk.Text(text_frame, width=50, height=15, font=("Consolas", 10))
        scrollbar = tk.Scrollbar(text_frame, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        text_widget.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        try:
            text_widget.insert("1.0", self.clipboard_get())
        except:
            pass

        def process_paste():
            raw_text = text_widget.get("1.0", "end-1c")
            lines = raw_text.strip().split('\n')
            new_data = []
            skipped = 0
            for line in lines:
                line = line.strip()
                if not line: continue
                parts = [p.strip() for p in (line.split(',') if ',' in line else line.split()) if p.strip() != '']
                if len(parts) < self.nn.layers[0] + self.nn.layers[-1]:
                    skipped += 1; continue
                try:
                    inputs = [float(parts[i]) for i in range(self.nn.layers[0])]
                    targets = [float(parts[self.nn.layers[0] + i]) for i in range(self.nn.layers[-1])]
                    new_data.append((inputs, targets))
                except ValueError:
                    skipped += 1; continue
            if new_data:
                self.training_data = new_data
                self.update_data_list()
                self.visualize_network()
                messagebox.showinfo("成功", f"粘贴了 {len(new_data)} 个数据点，跳过 {skipped} 行无效数据")
            else:
                messagebox.showwarning("警告", f"没有成功解析数据，跳过 {skipped} 行")
            dialog.destroy()

        btn_frame2 = tk.Frame(dialog, bg="#f5f5f5")
        btn_frame2.pack(pady=10)
        tk.Button(btn_frame2, text="确认导入", command=process_paste,
                  bg="#4CAF50", fg="white", width=10).pack(side="left", padx=5)
        tk.Button(btn_frame2, text="取消", command=dialog.destroy,
                  bg="#9E9E9E", fg="white", width=10).pack(side="left", padx=5)

    # ==================== 训练 ====================
    def train_network(self):
        if self.nn is None: messagebox.showerror("错误", "请先创建神经网络"); return
        if not self.training_data: messagebox.showerror("错误", "没有训练数据"); return
        epochs = self.epochs_var.get()
        learning_rate = self.lr_var.get()
        self.update()
        for epoch in range(epochs):
            total_error = 0
            for inputs, targets in self.training_data:
                total_error += self.nn.train(inputs, targets, learning_rate)
            avg_error = total_error / len(self.training_data)
            self.error_history.append(avg_error)
            self.current_epoch += 1
            if epoch % 10 == 0 or epoch == epochs - 1:
                self.status.set(f"训练中... {epoch + 1}/{epochs} 次迭代, 误差: {avg_error:.6f}")
                self.visualize_network()
                self.update()
        self.test_network()

    def test_network(self):
        if not self.training_data: return
        correct = 0
        for inputs, targets in self.training_data:
            outputs = self.nn.feedforward(inputs)
            predicted = 1 if outputs[0] > 0.5 else 0
            if predicted == targets[0]: correct += 1
        accuracy = correct / len(self.training_data) * 100
        messagebox.showinfo("训练完成", f"神经网络训练完成!\n准确率: {accuracy:.2f}%")

    def reset_network(self):
        if self.nn is not None:
            self.create_network()
            messagebox.showinfo("提示", "神经网络已重置")

    # ==================== 测试 ====================
    def show_test_result_window(self, inputs, outputs):
        result_win = tk.Toplevel(self)
        result_win.title("测试结果")
        result_win.geometry("400x500")
        result_win.configure(bg="#f5f5f5")
        tk.Label(result_win, text="神经网络测试结果", font=("Arial", 14, "bold"),
                 bg="#f5f5f5").pack(pady=10)

        input_frame = tk.LabelFrame(result_win, text="输入值", bg="#f5f5f5")
        input_frame.pack(fill="x", padx=10, pady=5)
        tk.Label(input_frame, text=", ".join(f"{x:.4f}" for x in inputs),
                 bg="white", relief="sunken", anchor="w", padx=10, pady=5).pack(fill="x")

        output_frame = tk.LabelFrame(result_win, text="输出值", bg="#f5f5f5")
        output_frame.pack(fill="x", padx=10, pady=5)
        tk.Label(output_frame, text=", ".join(f"{x:.4f}" for x in outputs),
                 bg="white", relief="sunken", anchor="w", padx=10, pady=5).pack(fill="x")

        if len(outputs) == 1:
            pred_class = 1 if outputs[0] > 0.5 else 0
            pred_prob = outputs[0] if pred_class == 1 else 1 - outputs[0]
            pred_frame = tk.LabelFrame(result_win, text="分类预测", bg="#f5f5f5")
            pred_frame.pack(fill="x", padx=10, pady=5)
            tk.Label(pred_frame, text=f"预测类别: {pred_class}　　置信度: {pred_prob:.2%}",
                     bg="white", relief="sunken", anchor="w", padx=10, pady=5).pack(fill="x")

        act_frame = tk.LabelFrame(result_win, text="各层神经元激活值", bg="#f5f5f5")
        act_frame.pack(fill="both", expand=True, padx=10, pady=5)
        text_widget = tk.Text(act_frame, width=45, height=15, font=("Courier", 10))
        scrollbar2 = tk.Scrollbar(act_frame, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar2.set)
        text_widget.pack(side="left", fill="both", expand=True)
        scrollbar2.pack(side="right", fill="y")
        for layer_idx, activations in enumerate(self.nn.activations):
            text_widget.insert(tk.END, f"层 {layer_idx} (共{len(activations)}个神经元):\n")
            for neuron_idx, act in enumerate(activations):
                text_widget.insert(tk.END, f"  神经元{neuron_idx + 1}: {act:.6f}\n")
            text_widget.insert(tk.END, "\n")
        text_widget.config(state="disabled")
        tk.Button(result_win, text="关闭", command=result_win.destroy,
                  bg="#9E9E9E", fg="white", width=10).pack(pady=10)

    def run_test(self):
        if self.nn is None: messagebox.showerror("错误", "请先创建神经网络"); return
        input_str = self.test_input_var.get()
        try:
            inputs = [float(x.strip()) for x in input_str.split(",")]
            if len(inputs) != self.nn.layers[0]:
                messagebox.showerror("错误", f"输入维度应为{self.nn.layers[0]}，实际为{len(inputs)}"); return
            outputs = self.nn.feedforward(inputs)
            self.test_result_var.set(", ".join(f"{x:.4f}" for x in outputs))
            self.show_test_result_window(inputs, outputs)
            self.visualize_activations()
            self.visualize_network()
        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字，用英文逗号','分隔")

    def visualize_activations(self):
        if self.nn is None or not hasattr(self.nn, 'activations'): return
        canvas = self.activation_canvas
        canvas.delete("all")
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        layer_count = len(self.nn.activations)
        if layer_count == 0: return
        layer_width = width / layer_count
        max_neurons = max(len(layer) for layer in self.nn.activations)
        neuron_height = min(20, (height - 30) / max_neurons) if max_neurons > 0 else 20

        canvas.create_text(width / 2, 10, text="神经网络激活值可视化",
                           font=("Arial", 9, "bold"), anchor=tk.N)
        for layer_idx, activations in enumerate(self.nn.activations):
            x = layer_idx * layer_width + layer_width / 2
            canvas.create_text(x, 25, text=f"层{layer_idx}", font=("Arial", 8))
            for neuron_idx, activation in enumerate(activations):
                y = 50 + neuron_idx * neuron_height
                intensity = min(255, int(abs(activation) * 200))
                fill_color = f"#{intensity:02x}0000" if activation < 0 else f"#00{intensity:02x}00"
                bar_width = min(30, layer_width - 10)
                canvas.create_rectangle(x - bar_width / 2, y, x + bar_width / 2,
                                        y + neuron_height - 5, fill=fill_color, outline="#333")
                canvas.create_text(x, y + (neuron_height - 5) / 2,
                                   text=f"{activation:.2f}", font=("Arial", 7), fill="#333")
        canvas.create_rectangle(10, height - 25, 25, height - 10, fill="#00FF00")
        canvas.create_text(40, height - 18, text="正激活", anchor=tk.W, font=("Arial", 8))
        canvas.create_rectangle(100, height - 25, 115, height - 10, fill="#FF0000")
        canvas.create_text(130, height - 18, text="负激活", anchor=tk.W, font=("Arial", 8))


if __name__ == "__main__":
    app = NeuralNetworkVisualizer()
    app.mainloop()