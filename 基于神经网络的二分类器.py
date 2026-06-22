import tkinter as tk
import math
import random
from tkinter import ttk, messagebox, simpledialog
'''
1.激活值可视化部分没显示
排版不好，塞不下了
可以直接显示在神经网络结构示意图的节点上
2.初学者懵逼
缺少操作说明
加上几个“？”按钮，鼠标移至上面显示对应区域提示
3.学习率作用？
'''

class NeuralNetwork:
    def __init__(self, input_size, hidden_layers, output_size):
        self.weights = []
        self.biases = []
        self.activations = [[0.0] * input_size]  # ← 初始就包含输入层

        # 输入层到第一个隐藏层
        prev_size = input_size
        for size in hidden_layers:
            self.weights.append(self._init_weights(prev_size, size))
            self.biases.append([0.0] * size)
            self.activations.append([0.0] * size)
            prev_size = size

        # 最后一个隐藏层到输出层
        self.weights.append(self._init_weights(prev_size, output_size))
        self.biases.append([0.0] * output_size)
        self.activations.append([0.0] * output_size)

        self.layers = [input_size] + hidden_layers + [output_size]

    def _init_weights(self, input_size, output_size):
        # 使用Xavier初始化权重
        return [[random.gauss(0, math.sqrt(2 / (input_size + output_size)))
                 for _ in range(output_size)]
                for _ in range(input_size)]

    def sigmoid(self, x):
        return 1.0 / (1.0 + math.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def feedforward(self, inputs):
        current = inputs
        self.activations = [inputs]  # 存储每一层的激活值

        for i in range(len(self.weights)):
            layer_output = []
            for j in range(len(self.weights[i][0])):
                weighted_sum = self.biases[i][j]
                for k in range(len(current)):
                    weighted_sum += current[k] * self.weights[i][k][j]
                output = self.sigmoid(weighted_sum)
                layer_output.append(output)

            current = layer_output
            self.activations.append(current)

        return current

    def train(self, inputs, targets, learning_rate=0.1):
        # 前向传播
        outputs = self.feedforward(inputs)

        # 反向传播
        errors = [targets[i] - outputs[i] for i in range(len(targets))]
        deltas = [errors[i] * self.sigmoid_derivative(outputs[i]) for i in range(len(outputs))]

        # 更新权重和偏置
        for i in range(len(self.weights) - 1, -1, -1):
            # 更新权重
            for j in range(len(self.weights[i])):
                for k in range(len(self.weights[i][j])):
                    self.weights[i][j][k] += learning_rate * deltas[k] * self.activations[i][j]

            # 更新偏置
            for k in range(len(self.biases[i])):
                self.biases[i][k] += learning_rate * deltas[k]

            # 计算上一层的误差
            if i > 0:
                next_errors = [0.0] * len(self.activations[i])
                for j in range(len(self.activations[i])):
                    error = 0.0
                    for k in range(len(deltas)):
                        error += self.weights[i][j][k] * deltas[k]
                    next_errors[j] = error

                deltas = [next_errors[j] * self.sigmoid_derivative(self.activations[i][j])
                          for j in range(len(self.activations[i]))]

        return sum(e * e for e in errors) / len(errors)  # 返回均方误差


class DataPointDialog(simpledialog.Dialog):
    """自定义对话框用于添加/编辑数据点"""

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

        # 如果正在编辑现有数据点，填充值
        if self.data_point:
            inputs, outputs = self.data_point
            for i, val in enumerate(inputs):
                self.input_entries[i].insert(0, str(val))
            for i, val in enumerate(outputs):
                self.output_entries[i].insert(0, str(val))

        return self.input_entries[0]  # 初始焦点

    def validate(self):
        try:
            # 验证输入值
            inputs = []
            for entry in self.input_entries:
                val = float(entry.get())
                inputs.append(val)

            # 验证输出值
            outputs = []
            for entry in self.output_entries:
                val = float(entry.get())
                outputs.append(val)

            self.result = (inputs, outputs)
            return True
        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字")
            return False


class NeuralNetworkVisualizer(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("神经网络可视化工具")
        self.geometry("1200x750")  # 增加高度以适应新功能
        self.configure(bg="#f0f0f0")

        self.nn = None
        self.training_data = []
        self.current_epoch = 0
        self.max_epochs = 1000
        self.learning_rate = 0.1
        self.error_history = []
        self.data_colors = ["#FF5252", "#FFC107", "#448AFF", "#4CAF50"]  # 不同类别的颜色

        self.create_widgets()


    def create_widgets(self):
        # 控制面板
        control_frame = tk.Frame(self, bg="#e0e0e0", padx=10, pady=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)

        # 神经网络配置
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

        # 数据管理
        data_frame = tk.LabelFrame(control_frame, text="数据管理", bg="#e0e0e0", padx=5, pady=5)
        data_frame.pack(fill=tk.X, pady=5)

        # 数据列表
        list_frame = tk.Frame(data_frame, bg="#e0e0e0")
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # 数据列表标题
        tk.Label(list_frame, text="数据点列表", bg="#e0e0e0", font=("Arial", 10, "bold")).pack(anchor="w")

        # 创建带滚动条的数据列表
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.data_listbox = tk.Listbox(list_frame, width=25, height=8,
                                       yscrollcommand=scrollbar.set, bg="white")
        self.data_listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        scrollbar.config(command=self.data_listbox.yview)

        # 数据操作按钮
        btn_frame = tk.Frame(data_frame, bg="#e0e0e0")
        btn_frame.pack(fill=tk.X, pady=5)

        tk.Button(btn_frame, text="添加数据", command=self.add_data_point,
                  bg="#9C27B0", fg="white", width=8).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame, text="编辑数据", command=self.edit_data_point,
                  bg="#3F51B5", fg="white", width=8).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame, text="删除数据", command=self.delete_data_point,
                  bg="#F44336", fg="white", width=8).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame, text="清除数据", command=self.clear_data,
                  bg="#FF5722", fg="white", width=8).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame, text="示例(XOR)", command=self.add_xor_samples,
                  bg="#607D8B", fg="white", width=10).pack(side=tk.RIGHT, padx=2)

        # 数据统计
        self.data_stats = tk.StringVar(value="数据点: 0")
        tk.Label(data_frame, textvariable=self.data_stats, bg="#e0e0e0",
                 font=("Arial", 9)).pack(anchor="w", pady=(0, 5))

        # 训练参数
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

        # 用户测试区域
        test_frame = tk.LabelFrame(control_frame, text="用户测试", bg="#e0e0e0", padx=5, pady=5)
        test_frame.pack(fill=tk.X, pady=5)

        # 输入框
        tk.Label(test_frame, text="测试输入:", bg="#e0e0e0").grid(row=0, column=0, sticky="w", pady=5)
        self.test_input_var = tk.StringVar(value="0, 0")
        self.test_input_entry = tk.Entry(test_frame, textvariable=self.test_input_var, width=20)
        self.test_input_entry.grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        # 测试按钮
        tk.Button(test_frame, text="运行测试", command=self.run_test,
                  bg="#9C27B0", fg="white").grid(row=1, column=0, columnspan=2, pady=5)

        # 测试结果
        result_frame = tk.Frame(test_frame, bg="#e0e0e0")
        result_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=5)

        #tk.Label(result_frame, text="测试结果:", bg="#e0e0e0").pack(side=tk.LEFT, padx=(0, 5))
        #self.test_result_var = tk.StringVar(value="等待测试...")
        #self.test_result_label = tk.Label(result_frame, textvariable=self.test_result_var,
        #                                  bg="white", relief=tk.SUNKEN, width=15)
        #self.test_result_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 可视化区域
        vis_frame = tk.Frame(self, bg="white")
        vis_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 创建画布
        self.canvas = tk.Canvas(vis_frame, bg="white", width=800, height=700)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # 状态栏
        self.status = tk.StringVar(value="准备就绪")
        status_bar = tk.Label(result_frame, textvariable=self.status, bd=1, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def create_network(self):
        try:
            input_size = self.input_size.get()
            hidden_layers = [int(x) for x in self.hidden_layers.get().split(",")]
            output_size = self.output_size.get()

            # 验证网络结构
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
            messagebox.showinfo("提示",f"创建了神经网络: 输入层={input_size}, 隐藏层={hidden_layers}, 输出层={output_size}")
        except Exception as e:
            messagebox.showerror("错误", f"创建网络时出错: {str(e)}")

    def visualize_network(self):
        if self.nn is None:
            return

        self.canvas.delete("all")
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        # 绘制标题
        self.canvas.create_text(width // 2, 20, text="神经网络结构可视化",
                                font=("Arial", 16, "bold"), fill="#333")

        # 计算布局
        max_layer_size = max(self.nn.layers)
        layer_count = len(self.nn.layers)
        neuron_radius = 20
        layer_spacing = (width - 100) / (layer_count - 1)
        vertical_spacing = (height - 150) / max_layer_size

        # 绘制神经元和连接
        for layer_idx, layer_size in enumerate(self.nn.layers):
            x = 50 + layer_idx * layer_spacing
            y_offset = (height - (layer_size - 1) * vertical_spacing) / 2

            # 绘制神经元
            for neuron_idx in range(layer_size):
                y = y_offset + neuron_idx * vertical_spacing
                self.canvas.create_oval(x - neuron_radius, y - neuron_radius,
                                        x + neuron_radius, y + neuron_radius,
                                        fill="#64B5F6", outline="#1976D2", width=2)

                # 绘制偏置
                if layer_idx > 0:
                    self.canvas.create_text(x - neuron_radius - 20, y,
                                            text=f"{self.nn.biases[layer_idx - 1][neuron_idx]:.2f}",
                                            font=("Arial", 12), fill="#000000")
                # 在绘制神经元的循环中，如果能获取激活值，则显示
                if layer_idx > 0 and hasattr(self.nn, 'activations') and layer_idx < len(self.nn.activations):
                    act_val = self.nn.activations[layer_idx][neuron_idx]
                    self.canvas.create_text(x, y, text=f"{act_val:.2f}",
                                            font=("Arial", 8), fill="#333")        

            # 绘制连接
            if layer_idx < layer_count - 1:
                next_layer_size = self.nn.layers[layer_idx + 1]
                next_x = 50 + (layer_idx + 1) * layer_spacing
                next_y_offset = (height - (next_layer_size - 1) * vertical_spacing) / 2

                for i in range(layer_size):
                    for j in range(next_layer_size):
                        start_y = y_offset + i * vertical_spacing
                        end_y = next_y_offset + j * vertical_spacing

                        # 根据权重值确定线条颜色和宽度
                        weight = self.nn.weights[layer_idx][i][j]
                        color = "#E91E63" if weight < 0 else "#4CAF50"
                        width_val = min(3, abs(weight) * 2) + 0.5

                        self.canvas.create_line(x + neuron_radius, start_y,
                                                next_x - neuron_radius, end_y,
                                                fill=color, width=width_val)

        # 绘制图例
        self.canvas.create_text(100, height - 80, text="激活值", fill="#333")
        self.canvas.create_text(100, height - 60, text="偏置", fill="#000000")
        self.canvas.create_text(100, height - 40, text="正向权重", fill="#4CAF50")
        self.canvas.create_text(100, height - 20, text="负向权重", fill="#E91E63")

        # 绘制误差曲线
        if self.error_history:
            self.draw_error_chart()

        # 绘制数据点（仅当输入层为2时）
        if self.nn.layers[0] == 2 and self.training_data:
            self.draw_data_points()

    def draw_data_points(self):
        """在画布上绘制训练数据点（仅适用于2D输入）"""
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        # 创建数据点区域
        data_area_size = min(200, width * 0.3)
        data_x = width - data_area_size - 20
        data_y = 50
        self.canvas.create_rectangle(data_x, data_y,
                                     data_x + data_area_size, data_y + data_area_size,
                                     fill="#F5F5F5", outline="#BDBDBD")

        # 绘制标题
        self.canvas.create_text(data_x + data_area_size // 2, data_y - 15,
                                text="训练数据点 (2D)", font=("Arial", 10, "bold"))

        # 绘制坐标轴
        self.canvas.create_line(data_x + 10, data_y + data_area_size - 10,
                                data_x + data_area_size - 10, data_y + data_area_size - 10,
                                arrow=tk.LAST)
        self.canvas.create_line(data_x + 10, data_y + data_area_size - 10,
                                data_x + 10, data_y + 10,
                                arrow=tk.LAST)

        self.canvas.create_text(data_x + data_area_size - 5, data_y + data_area_size - 10,
                                text="X", anchor=tk.NE)
        self.canvas.create_text(data_x + 10, data_y + 5, text="Y", anchor=tk.NW)

        # 收集所有有效数据点
        valid_points = []
        for inputs, _ in self.training_data:
            # 确保数据点有效
            if len(inputs) != 2:
                continue

            try:
                x_val = float(inputs[0])
                y_val = float(inputs[1])
                valid_points.append((x_val, y_val))
            except (ValueError, TypeError):
                continue

        # 计算数据范围
        if valid_points:
            x_vals = [p[0] for p in valid_points]
            y_vals = [p[1] for p in valid_points]

            min_x = min(x_vals)
            max_x = max(x_vals)
            min_y = min(y_vals)
            max_y = max(y_vals)

            # 添加边距
            x_range = max_x - min_x
            y_range = max_y - min_y

            if x_range == 0:
                min_x -= 0.5
                max_x += 0.5
                x_range = 1.0

            if y_range == 0:
                min_y -= 0.5
                max_y += 0.5
                y_range = 1.0
        else:
            # 默认范围
            min_x, max_x = -1, 1
            min_y, max_y = -1, 1
            x_range = 2.0
            y_range = 2.0

        # 绘制坐标轴标签
        self.canvas.create_text(data_x + 10, data_y + data_area_size - 10,
                                text=f"{min_x:.1f}", anchor=tk.SW)
        self.canvas.create_text(data_x + data_area_size - 10, data_y + data_area_size - 10,
                                text=f"{max_x:.1f}", anchor=tk.SE)
        self.canvas.create_text(data_x + 10, data_y + 10,
                                text=f"{max_y:.1f}", anchor=tk.NW)
        self.canvas.create_text(data_x + 10, data_y + data_area_size - 10,
                                text=f"{min_y:.1f}", anchor=tk.SW)

        # 绘制数据点
        for i, (inputs, targets) in enumerate(self.training_data):
            # 确保数据点有效
            if len(inputs) != 2:
                continue

            try:
                x_val = float(inputs[0])
                y_val = float(inputs[1])
            except (ValueError, TypeError):
                continue

            # 缩放数据点到绘图区域
            x = data_x + 20 + ((x_val - min_x) / x_range) * (data_area_size - 40)
            y = data_y + data_area_size - 20 - ((y_val - min_y) / y_range) * (data_area_size - 40)

            #print(x,y,len(targets))
            '''
            # 方法1: 彩虹色轮表示法（适合2-3个输出）
            if len(targets) > 0:
                try:
                    # 计算平均角度（HSV色轮）
                    hue = 0.0
                    valid_targets = []

                    # 收集有效目标值
                    for t in targets:
                        try:
                            val = float(t)
                            if 0 <= val <= 1:  # 确保在[0,1]范围内
                                valid_targets.append(val)
                        except (ValueError, TypeError):
                            pass

                    # 计算颜色
                    if valid_targets:
                        # 使用第一个输出值作为色调
                        hue = valid_targets[0] * 360  # 0-360度

                        # 如果有多个输出，使用饱和度表示第二个输出值
                        saturation = 1.0
                        if len(valid_targets) > 1:
                            saturation = min(max(valid_targets[1], 0.3), 1.0)  # 限制最小饱和度

                        # 使用亮度表示第三个输出值（如果有）
                        value = 1.0
                        if len(valid_targets) > 2:
                            value = min(max(valid_targets[2], 0.3), 1.0)  # 限制最小亮度

                        # 将HSV转换为RGB
                        color = self.hsv_to_rgb(hue, saturation, value)
                    else:
                        color = "#CCCCCC"  # 灰色表示无效值

                    # 绘制数据点（彩虹色）
                    self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5,
                                            fill=color, outline="#333", width=1)
                except (ValueError, TypeError):
                    self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5,
                                            fill="#CCCCCC", outline="#333", width=1)
            else:
                # 没有目标值，使用默认颜色
                self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5,
                                        fill="#999999", outline="#333", width=1)
            '''
            # 方法2: 多圆点表示法（适合更多输出）
            if len(targets) >= 1:
                # 为每个输出值绘制一个小圆点
                num_outputs = min(len(targets), 5)  # 最多显示5个输出
                dot_size = 3
                dot_spacing = 6
                start_x = x - (num_outputs - 1) * dot_spacing / 2

                #print(num_outputs)

                for j in range(num_outputs):
                    try:
                        target_val = float(targets[j])
                        # 使用离散颜色
                        color_idx = min(int(target_val * (len(self.data_colors) - 1)), len(self.data_colors) - 1)
                        color = self.data_colors[color_idx]
                    except (ValueError, TypeError):
                        color = "#CCCCCC"  # 灰色表示无效值

                    dot_x = start_x + j * dot_spacing
                    self.canvas.create_oval(dot_x - dot_size, y - dot_size,
                                            dot_x + dot_size, y + dot_size,
                                            fill=color, outline="#333", width=1)
                    #print(dot_x - dot_size, y - dot_size, dot_x + dot_size, y + dot_size)

            # 绘制标签
            if len(self.training_data) < 20:
                self.canvas.create_text(x + 8, y - 8, text=f"#{i + 1}",
                                        font=("Arial", 8), anchor=tk.W)

        # 绘制图例
        self.canvas.create_text(data_x + data_area_size // 2, data_y + data_area_size + 15,
                                text="输出值: 低", fill=self.data_colors[0])
        self.canvas.create_text(data_x + data_area_size // 2, data_y + data_area_size + 30,
                                text="输出值: 高", fill=self.data_colors[-1])
        '''
        # 添加彩虹色轮说明
        self.canvas.create_text(data_x + data_area_size // 2, data_y + data_area_size + 45,
                                text="主色: 第一输出, 饱和度: 第二输出",
                                font=("Arial", 8), fill="#666")
        '''
    def hsv_to_rgb(self, h, s, v):
        """将HSV颜色转换为RGB颜色"""
        h = float(h)
        s = float(s)
        v = float(v)
        h60 = h / 60.0
        h60f = math.floor(h60)
        hi = int(h60f) % 6
        f = h60 - h60f
        p = v * (1 - s)
        q = v * (1 - f * s)
        t = v * (1 - (1 - f) * s)

        if hi == 0:
            r, g, b = v, t, p
        elif hi == 1:
            r, g, b = q, v, p
        elif hi == 2:
            r, g, b = p, v, t
        elif hi == 3:
            r, g, b = p, q, v
        elif hi == 4:
            r, g, b = t, p, v
        elif hi == 5:
            r, g, b = v, p, q

        r, g, b = int(r * 255), int(g * 255), int(b * 255)
        return f"#{r:02x}{g:02x}{b:02x}"
    def draw_error_chart(self):
        if not self.error_history:
            return

        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        chart_height = 150
        chart_width = 300
        chart_x = width - chart_width - 20
        chart_y = height - chart_height - 20

        # 绘制图表背景
        self.canvas.create_rectangle(chart_x, chart_y,
                                     chart_x + chart_width, chart_y + chart_height,
                                     fill="#F5F5F5", outline="#BDBDBD")

        # 绘制标题
        self.canvas.create_text(chart_x + chart_width // 2, chart_y - 15,
                                text="训练误差曲线", font=("Arial", 10, "bold"))

        # 绘制坐标轴
        self.canvas.create_line(chart_x + 10, chart_y + chart_height - 10,
                                chart_x + chart_width - 10, chart_y + chart_height - 10,
                                arrow=tk.LAST)
        self.canvas.create_line(chart_x + 10, chart_y + chart_height - 10,
                                chart_x + 10, chart_y + 10,
                                arrow=tk.LAST)

        self.canvas.create_text(chart_x + chart_width - 5, chart_y + chart_height - 10,
                                text="迭代", anchor=tk.NE)
        self.canvas.create_text(chart_x + 10, chart_y + 5, text="误差", anchor=tk.NW)

        # 计算数据点
        max_error = max(self.error_history) if max(self.error_history) > 0 else 1
        min_error = min(self.error_history)

        points = []
        for i, error in enumerate(self.error_history):
            x = chart_x + 20 + (i / len(self.error_history)) * (chart_width - 40)
            y = chart_y + chart_height - 20 - (error / max_error) * (chart_height - 40)
            points.append((x, y))

        # 绘制曲线
        if len(points) > 1:
            self.canvas.create_line(points, fill="#2196F3", smooth=True, width=2)

        # 绘制当前误差
        last_error = self.error_history[-1]
        self.canvas.create_text(chart_x + chart_width // 2, chart_y + 20,
                                text=f"当前误差: {last_error:.6f}",
                                font=("Arial", 10), fill="#E91E63")


    def update_data_list(self):
        """更新数据列表显示"""
        self.data_listbox.delete(0, tk.END)

        for i, (inputs, outputs) in enumerate(self.training_data):
            input_str = ", ".join(f"{x:.2f}" for x in inputs)
            output_str = ", ".join(f"{y:.2f}" for y in outputs)
            self.data_listbox.insert(tk.END, f"#{i + 1}: [{input_str}] -> [{output_str}]")

        self.data_stats.set(f"数据点: {len(self.training_data)}")
        #messagebox.showinfo("提示",f"数据点已更新，当前数量: {len(self.training_data)}")

    def add_data_point(self):
        """添加新的数据点"""
        if self.nn is None:
            messagebox.showerror("错误", "请先创建神经网络")
            return

        dialog = DataPointDialog(self, "添加数据点", self.nn.layers[0], self.nn.layers[-1])
        if hasattr(dialog, 'result') and dialog.result:
            inputs, targets = dialog.result

            # 验证数据点维度
            if len(inputs) != self.nn.layers[0]:
                messagebox.showerror("错误", f"输入维度应为{self.nn.layers[0]}，实际为{len(inputs)}")
                return

            if len(targets) != self.nn.layers[-1]:
                messagebox.showerror("错误", f"输出维度应为{self.nn.layers[-1]}，实际为{len(targets)}")
                return

            self.training_data.append(dialog.result)
            self.update_data_list()
            messagebox.showinfo("提示",f"添加了新的数据点: 输入={inputs}, 输出={targets}")
            self.visualize_network()

    def edit_data_point(self):
        """编辑选中的数据点"""
        if self.nn is None:
            messagebox.showerror("错误", "请先创建神经网络")
            return

        selected = self.data_listbox.curselection()
        if not selected:
            messagebox.showwarning("警告", "请先选择一个数据点")
            return

        index = selected[0]
        data_point = self.training_data[index]

        dialog = DataPointDialog(self, "编辑数据点", self.nn.layers[0], self.nn.layers[-1], data_point)
        if hasattr(dialog, 'result') and dialog.result:
            inputs, targets = dialog.result

            # 验证数据点维度
            if len(inputs) != self.nn.layers[0]:
                messagebox.showerror("错误", f"输入维度应为{self.nn.layers[0]}，实际为{len(inputs)}")
                return

            if len(targets) != self.nn.layers[-1]:
                messagebox.showerror("错误", f"输出维度应为{self.nn.layers[-1]}，实际为{len(targets)}")
                return

            self.training_data[index] = dialog.result
            self.update_data_list()
            messagebox.showinfo("提示",f"更新了数据点 #{index + 1}")
            self.visualize_network()

    def delete_data_point(self):
        """删除选中的数据点"""
        selected = self.data_listbox.curselection()
        if not selected:
            messagebox.showwarning("警告", "请先选择一个数据点")
            return

        index = selected[0]
        deleted_point = self.training_data.pop(index)
        self.update_data_list()
        messagebox.showinfo("提示",f"删除了数据点 #{index + 1}")
        self.visualize_network()

    def clear_data(self):
        """清除所有数据点"""
        if messagebox.askyesno("确认", "确定要清除所有训练数据吗？"):
            self.training_data = []
            self.update_data_list()
            messagebox.showinfo("提示","训练数据已清除")
            self.visualize_network()

    def add_xor_samples(self):
        """添加XOR问题的样本数据"""
        if self.nn is None:
            messagebox.showerror("错误", "请先创建神经网络")
            return

        if self.nn.layers[0] != 2 or self.nn.layers[-1] != 1:
            messagebox.showerror("错误", "XOR样本要求输入层=2, 输出层=1")
            return

        xor_samples = [
            ([0, 0], [0]),
            ([0, 1], [1]),
            ([1, 0], [1]),
            ([1, 1], [0])
        ]

        for sample in xor_samples:
            self.training_data.append(sample)

        self.update_data_list()
        messagebox.showinfo("提示","已添加4个XOR样本数据")
        self.visualize_network()

    def train_network(self):
        if self.nn is None:
            messagebox.showerror("错误", "请先创建神经网络")
            return

        if not self.training_data:
            messagebox.showerror("错误", "没有训练数据")
            return

        epochs = self.epochs_var.get()
        learning_rate = self.lr_var.get()

        self.update()

        for epoch in range(epochs):
            total_error = 0
            for inputs, targets in self.training_data:
                error = self.nn.train(inputs, targets, learning_rate)
                total_error += error

            avg_error = total_error / len(self.training_data)
            self.error_history.append(avg_error)
            self.current_epoch += 1

            if epoch % 10 == 0 or epoch == epochs - 1:
                self.status.set(f"训练中... {epoch + 1}/{epochs} 次迭代, 误差: {avg_error:.6f}")
                self.visualize_network()
                self.update()

        # 测试网络
        self.test_network()


    def test_network(self):
        if not self.training_data:
            return

        correct = 0
        for inputs, targets in self.training_data:
            outputs = self.nn.feedforward(inputs)
            predicted = 1 if outputs[0] > 0.5 else 0
            target = targets[0]
            if predicted == target:
                correct += 1

        accuracy = correct / len(self.training_data) * 100
        #self.status.set(f"训练完成! 准确率: {accuracy:.2f}%")
        messagebox.showinfo("训练完成", f"神经网络训练完成!\n准确率: {accuracy:.2f}%")

    def reset_network(self):
        if self.nn is not None:
            self.create_network()
            messagebox.showinfo("提示","神经网络已重置")


    def show_test_result_window(self, inputs, outputs):
        """弹出一个独立窗口显示详细的测试结果与每层激活值"""
        result_win = tk.Toplevel(self)
        result_win.title("测试结果")
        result_win.geometry("400x500")
        result_win.configure(bg="#f5f5f5")
        
        # 标题
        tk.Label(result_win, text="神经网络测试结果", font=("Arial", 14, "bold"),
                bg="#f5f5f5").pack(pady=10)
        
        # 输入值
        input_frame = tk.LabelFrame(result_win, text="输入值", bg="#f5f5f5")
        input_frame.pack(fill="x", padx=10, pady=5)
        input_str = ", ".join(f"{x:.4f}" for x in inputs)
        tk.Label(input_frame, text=input_str, bg="white", relief="sunken",
                anchor="w", padx=10, pady=5).pack(fill="x")
        
        # 输出值
        output_frame = tk.LabelFrame(result_win, text="输出值", bg="#f5f5f5")
        output_frame.pack(fill="x", padx=10, pady=5)
        output_str = ", ".join(f"{x:.4f}" for x in outputs)
        tk.Label(output_frame, text=output_str, bg="white", relief="sunken",
                anchor="w", padx=10, pady=5).pack(fill="x")
        
        # 二分类预测（如果输出维度为1）
        if len(outputs) == 1:
            pred_class = 1 if outputs[0] > 0.5 else 0
            pred_prob = outputs[0] if pred_class == 1 else 1 - outputs[0]
            pred_frame = tk.LabelFrame(result_win, text="分类预测", bg="#f5f5f5")
            pred_frame.pack(fill="x", padx=10, pady=5)
            tk.Label(pred_frame, text=f"预测类别: {pred_class}　　置信度: {pred_prob:.2%}",
                    bg="white", relief="sunken", anchor="w", padx=10, pady=5).pack(fill="x")
        
        # 各层激活值
        act_frame = tk.LabelFrame(result_win, text="各层神经元激活值", bg="#f5f5f5")
        act_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        # 使用带滚动条的 Text 展示
        text_widget = tk.Text(act_frame, width=45, height=15, font=("Courier", 10))
        scrollbar = tk.Scrollbar(act_frame, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        text_widget.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # 插入激活值文本
        for layer_idx, activations in enumerate(self.nn.activations):
            text_widget.insert(tk.END, f"层 {layer_idx} (共{len(activations)}个神经元):\n")
            for neuron_idx, act in enumerate(activations):
                text_widget.insert(tk.END, f"  神经元{neuron_idx+1}: {act:.6f}\n")
            text_widget.insert(tk.END, "\n")
        text_widget.config(state="disabled")  # 只读
        
        # 关闭按钮
        tk.Button(result_win, text="关闭", command=result_win.destroy,
                bg="#9E9E9E", fg="white", width=10).pack(pady=10)

    def run_test(self):
        if self.nn is None:
            messagebox.showerror("错误", "请先创建神经网络")
            return

        input_str = self.test_input_var.get()
        try:
            inputs = [float(x.strip()) for x in input_str.split(",")]
            if len(inputs) != self.nn.layers[0]:
                messagebox.showerror("错误", f"输入维度应为{self.nn.layers[0]}，实际为{len(inputs)}")
                return
            
            outputs = self.nn.feedforward(inputs)
            

            # 弹出详细结果窗口
            self.show_test_result_window(inputs, outputs)

            # 保留主界面激活值可视化条状图
            self.visualize_activations()

            # 刷新主画布上的激活值标注
            self.visualize_network()   

        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字，用英文逗号','分隔")

    def visualize_activations(self):
        """可视化神经网络各层的激活值"""
        if self.nn is None or not hasattr(self.nn, 'activations'):
            return

        canvas = self.activation_canvas
        canvas.delete("all")
        width = canvas.winfo_width()
        height = canvas.winfo_height()

        # 计算布局参数
        layer_count = len(self.nn.activations)
        if layer_count == 0:
            return

        layer_width = width / layer_count
        max_neurons = max(len(layer) for layer in self.nn.activations)
        neuron_height = min(20, (height - 30) / max_neurons) if max_neurons > 0 else 20

        # 绘制标题
        canvas.create_text(width / 2, 10, text="神经网络激活值可视化",
                           font=("Arial", 9, "bold"), anchor=tk.N)

        # 绘制各层激活值
        for layer_idx, activations in enumerate(self.nn.activations):
            x = layer_idx * layer_width + layer_width / 2
            layer_name = f"层{layer_idx}"

            # 绘制层标签
            canvas.create_text(x, 25, text=layer_name, font=("Arial", 8))

            # 绘制神经元激活值
            for neuron_idx, activation in enumerate(activations):
                y = 50 + neuron_idx * neuron_height

                # 计算激活值颜色（红色为负，绿色为正）
                color = "#FF5252" if activation < 0 else "#4CAF50"
                intensity = min(255, int(abs(activation) * 200))

                # 创建渐变填充
                if activation < 0:
                    fill_color = f"#{intensity:02x}0000"
                else:
                    fill_color = f"#00{intensity:02x}00"

                # 绘制神经元激活值矩形
                bar_width = min(30, layer_width - 10)
                canvas.create_rectangle(x - bar_width / 2, y,
                                        x + bar_width / 2, y + neuron_height - 5,
                                        fill=fill_color, outline="#333")

                # 显示激活值
                canvas.create_text(x, y + (neuron_height - 5) / 2,
                                   text=f"{activation:.2f}",
                                   font=("Arial", 7), fill="#333")

        # 绘制图例
        canvas.create_rectangle(10, height - 25, 25, height - 10, fill="#00FF00")
        canvas.create_text(40, height - 18, text="正激活", anchor=tk.W, font=("Arial", 8))
        canvas.create_rectangle(100, height - 25, 115, height - 10, fill="#FF0000")
        canvas.create_text(130, height - 18, text="负激活", anchor=tk.W, font=("Arial", 8))


if __name__ == "__main__":
    app = NeuralNetworkVisualizer()
    app.mainloop()