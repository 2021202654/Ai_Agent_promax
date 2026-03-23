# graphene_gui.py (现代化高颜值桌面端窗口)
import sys
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                             QComboBox, QMessageBox, QGroupBox, QTextEdit, QGridLayout)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
import qdarktheme
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# 导入我们的“物理发动机”
from graphene_tools import _predict_core, load_resources

class GrapheneModernGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🧪 石墨烯热导率智能预测系统 (Physics-Informed GPR)")
        self.resize(1100, 650)
        
        # 强制唤醒底层模型
        load_resources()

        # 主控件与布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # ================= 左侧：控制面板 =================
        left_panel = QVBoxLayout()
        left_panel.setContentsMargins(10, 10, 20, 10)
        
        # 1. 参数输入区
        input_group = QGroupBox("⚙️ 材料参数设置")
        input_group.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        grid = QGridLayout()
        grid.setSpacing(15)
        
        # 温度
        grid.addWidget(QLabel("温度 (K):"), 0, 0)
        self.input_temp = QLineEdit("300")
        grid.addWidget(self.input_temp, 0, 1)
        
        # 长度
        grid.addWidget(QLabel("长度 (μm):"), 1, 0)
        self.input_length = QLineEdit("5.0")
        grid.addWidget(self.input_length, 1, 1)
        
        # 缺陷率
        grid.addWidget(QLabel("缺陷率 (0~0.1):"), 2, 0)
        self.input_defect = QLineEdit("0.0")
        grid.addWidget(self.input_defect, 2, 1)
        
        # 层数
        grid.addWidget(QLabel("层数 (Layers):"), 3, 0)
        self.input_layers = QLineEdit("1")
        grid.addWidget(self.input_layers, 3, 1)
        
        # 基底
        grid.addWidget(QLabel("基底状态:"), 4, 0)
        self.combo_sub = QComboBox()
        self.combo_sub.addItems(["Suspended", "SiO2", "SiC"])
        grid.addWidget(self.combo_sub, 4, 1)
        
        input_group.setLayout(grid)
        left_panel.addWidget(input_group)
        
        # 2. 预测按钮
        self.btn_predict = QPushButton("🚀 开始预测")
        self.btn_predict.setMinimumHeight(45)
        self.btn_predict.setStyleSheet("""
            QPushButton { background-color: #0d6efd; color: white; border-radius: 5px; font-weight: bold; font-size: 14px;}
            QPushButton:hover { background-color: #0b5ed7; }
        """)
        self.btn_predict.clicked.connect(self.run_prediction)
        left_panel.addWidget(self.btn_predict)
        
        # 3. 结果展示区
        result_group = QGroupBox("📊 诊断结果")
        result_group.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        res_layout = QVBoxLayout()
        self.text_result = QTextEdit()
        self.text_result.setReadOnly(True)
        self.text_result.setFont(QFont("Consolas", 11))
        self.text_result.setStyleSheet("background-color: #1e1e1e; color: #4af626;") # 黑底绿字极客风
        res_layout.addWidget(self.text_result)
        result_group.setLayout(res_layout)
        left_panel.addWidget(result_group)
        
        main_layout.addLayout(left_panel, stretch=1)
        
        # ================= 右侧：可视化图表 =================
        right_panel = QVBoxLayout()
        self.figure = Figure(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        right_panel.addWidget(self.canvas)
        main_layout.addLayout(right_panel, stretch=2)

        # 启动时默认画个图
        self.plot_trend(300, 5.0, 0.0, 1, "Suspended")

    def run_prediction(self):
        """点击预测按钮时的核心逻辑"""
        try:
            # 提取用户输入
            T = float(self.input_temp.text())
            L = float(self.input_length.text())
            D = float(self.input_defect.text())
            layers = int(self.input_layers.text())
            sub = self.combo_sub.currentText()
            
            self.text_result.setText("正在调用 GPR 引擎计算...")
            QApplication.processEvents() # 刷新UI
            
            # 🚀 完美解决解包错误：这里用 4 个变量接收！
            pred_k, std, theory_k, warn = _predict_core(L, T, D, layers, 0.0, sub)
            
            # 格式化输出文本
            res_text = f"=== 预测报告 ===\n\n"
            res_text += f"物理理论基准值 : {theory_k:.2f} W/mK\n"
            res_text += f"AI GPR 修正后  : {pred_k:.2f} W/mK\n"
            res_text += f"模型不确定度   : ± {(pred_k * std * 0.15):.2f} W/mK\n"
            
            if warn:
                res_text += f"\n[!] 触发物理护栏:\n{warn}"
                QMessageBox.warning(self, "物理边界警告", warn)
                
            self.text_result.setText(res_text)
            
            # 同步更新右侧图表
            self.plot_trend(T, L, D, layers, sub)
            
        except ValueError:
            QMessageBox.critical(self, "输入错误", "请确保所有输入框中填写的都是有效的数字！")
        except Exception as e:
            QMessageBox.critical(self, "系统错误", f"发生未知错误: {str(e)}")

    def plot_trend(self, current_T, L, D, layers, sub):
        """画一条当前参数下的温度趋势曲线"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        t_range = np.linspace(100, 800, 15)
        k_preds = []
        k_theories = []
        
        for t in t_range:
            # 🚀 完美解决解包错误：循环画图时也用 4 个变量接收！
            pk, _, tk, _ = _predict_core(L, t, D, layers, 0.0, sub)
            k_preds.append(pk)
            k_theories.append(tk)
            
        ax.plot(t_range, k_preds, 'o-', color='#0d6efd', lw=2, label='GPR Model Prediction')
        ax.plot(t_range, k_theories, '--', color='#6c757d', lw=2, label='Pure Physics Theory')
        
        # 画一个红星标出当前用户查询的点
        current_pk, _, _, _ = _predict_core(L, current_T, D, layers, 0.0, sub)
        ax.plot([current_T], [current_pk], '*', color='red', markersize=15, label='Current State')
        
        ax.set_title(f"Thermal Conductivity Trend (L={L}μm, Defect={D*100}%)", fontsize=12)
        ax.set_xlabel("Temperature (K)", fontsize=10)
        ax.set_ylabel("Thermal Conductivity (W/mK)", fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend()
        self.canvas.draw()

# ========== 程序的启动入口 ==========
if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 🌟 一键开启顶级现代黑客风格！
    app.setStyleSheet(qdarktheme.load_stylesheet("dark"))
    
    # 这里使用的是我们在上面定义好的类名
    window = GrapheneModernGUI() 
    window.show()
    
    sys.exit(app.exec())