import sys
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QFileDialog, 
                             QMessageBox, QFrame, QGraphicsDropShadowEffect)
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor
from PyQt5.QtCore import Qt

class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x):
        return x + self.block(x)

class Generator(nn.Module):
    def __init__(self, input_nc, output_nc, n_residual_blocks=9):
        super(Generator, self).__init__()
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        ]

        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features *= 2

        for _ in range(n_residual_blocks):
            model += [ResidualBlock(in_features)]

        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features //= 2

        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_nc, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)

class StyleTransferApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Style Transfer Studio")
        self.setGeometry(100, 100, 1100, 750)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1a1b26;
            }
            QLabel {
                color: #c0caf5;
                font-family: 'Segoe UI', sans-serif;
            }
            QFrame {
                background-color: #24283b;
                border-radius: 12px;
            }
        """)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_image_path = None
        self.current_result_image = None
        self.model = None
        
        self.init_model()
        self.initUI()

    def init_model(self):
        try:
            self.model = Generator(3, 3).to(self.device)
            model_path = "G_AB.pth"
            
            if os.path.exists(model_path):
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.model.eval()
            else:
                QMessageBox.warning(self, "Model Missing", f"'{model_path}' not found in directory.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Model loading failed:\n{str(e)}")

    def initUI(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(30, 30, 30, 30)
        main_layout.setSpacing(20)

        header_layout = QVBoxLayout()
        title = QLabel("Style Transfer")
        title.setFont(QFont("Segoe UI", 26, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #7aa2f7; margin-bottom: 5px;")
        
        subtitle = QLabel("Turn your photos into art")
        subtitle.setFont(QFont("Segoe UI", 12))
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #565f89;")
        
        header_layout.addWidget(title)
        header_layout.addWidget(subtitle)
        main_layout.addLayout(header_layout)

        images_layout = QHBoxLayout()
        images_layout.setSpacing(30)
        
        self.frame_input = QFrame()
        self.frame_input.setFixedSize(480, 480)
        self.frame_input.setStyleSheet("background-color: #1f2335; border: 2px dashed #414868;")
        input_inner = QVBoxLayout(self.frame_input)
        
        self.lbl_input = QLabel("No Image Selected")
        self.lbl_input.setAlignment(Qt.AlignCenter)
        self.lbl_input.setStyleSheet("color: #414868; font-size: 16px; font-weight: bold;")
        input_inner.addWidget(self.lbl_input)

        self.frame_output = QFrame()
        self.frame_output.setFixedSize(480, 480)
        self.frame_output.setStyleSheet("background-color: #1f2335; border: 2px solid #7aa2f7;")
        output_inner = QVBoxLayout(self.frame_output)
        
        self.lbl_output = QLabel("Result Preview")
        self.lbl_output.setAlignment(Qt.AlignCenter)
        self.lbl_output.setStyleSheet("color: #414868; font-size: 16px; font-weight: bold;")
        output_inner.addWidget(self.lbl_output)

        images_layout.addStretch()
        images_layout.addWidget(self.frame_input)
        images_layout.addWidget(self.frame_output)
        images_layout.addStretch()
        main_layout.addLayout(images_layout)

        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(20)

        self.btn_load = QPushButton("Select Image")
        self.style_button(self.btn_load, "#7aa2f7", "#3d59a1")
        self.btn_load.clicked.connect(self.load_image)

        self.btn_convert = QPushButton("Convert")
        self.style_button(self.btn_convert, "#9ece6a", "#739e3b")
        self.btn_convert.clicked.connect(self.convert_image)

        self.btn_save = QPushButton("Save Image")
        self.style_button(self.btn_save, "#bb9af7", "#9d7cd8")
        self.btn_save.setEnabled(False)
        self.btn_save.setGraphicsEffect(self.opacity_effect(0.5))
        self.btn_save.clicked.connect(self.save_image)

        controls_layout.addStretch()
        controls_layout.addWidget(self.btn_load)
        controls_layout.addWidget(self.btn_convert)
        controls_layout.addWidget(self.btn_save)
        controls_layout.addStretch()

        main_layout.addLayout(controls_layout)

    def style_button(self, button, color, hover_color):
        button.setFixedSize(160, 50)
        button.setCursor(Qt.PointingHandCursor)
        button.setFont(QFont("Segoe UI", 11, QFont.Bold))
        button.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                color: #15161e;
                border-radius: 25px;
                border: none;
            }}
            QPushButton:hover {{
                background-color: {hover_color};
                color: white;
            }}
            QPushButton:pressed {{
                background-color: {color};
                margin-top: 2px;
            }}
        """)
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(15)
        shadow.setColor(QColor(0, 0, 0, 80))
        shadow.setOffset(0, 5)
        button.setGraphicsEffect(shadow)

    def opacity_effect(self, opacity):
        eff = QGraphicsDropShadowEffect()
        eff.setColor(QColor(0, 0, 0, 0))
        return eff

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg)")
        if path:
            self.input_image_path = path
            self.show_image_in_label(path, self.lbl_input, self.frame_input.size())
            
            self.lbl_output.clear()
            self.lbl_output.setText("Ready")
            self.current_result_image = None
            self.btn_save.setEnabled(False)
            self.btn_save.setGraphicsEffect(self.opacity_effect(0.5))

    def convert_image(self):
        if not self.input_image_path:
            QMessageBox.warning(self, "Warning", "Please select an image first.")
            return

        if self.model is None:
            QMessageBox.critical(self, "Error", "Model not loaded.")
            return

        try:
            img = Image.open(self.input_image_path).convert('RGB')
            w, h = img.size

            max_dim = 1280
            if max(w, h) > max_dim:
                ratio = max_dim / max(w, h)
                w = int(w * ratio)
                h = int(h * ratio)
            
            w = w - (w % 4)
            h = h - (h % 4)
            
            img = img.resize((w, h), Image.BICUBIC)

            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])

            img_tensor = transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(img_tensor)

            output = output.squeeze(0).cpu()
            output = (output * 0.5 + 0.5).clamp(0, 1)
            
            self.current_result_image = transforms.ToPILImage()(output)
            
            self.show_pil_image_in_label(self.current_result_image, self.lbl_output, self.frame_output.size())
            
            self.btn_save.setEnabled(True)
            self.style_button(self.btn_save, "#bb9af7", "#9d7cd8")

        except Exception as e:
            QMessageBox.critical(self, "Processing Error", str(e))

    def save_image(self):
        if self.current_result_image and self.input_image_path:
            dir_name = os.path.dirname(self.input_image_path)
            base_name = os.path.splitext(os.path.basename(self.input_image_path))[0]
            default_name = os.path.join(dir_name, f"{base_name}_ghibli.jpg")

            save_path, _ = QFileDialog.getSaveFileName(self, "Save Image", default_name, "JPG Image (*.jpg);;PNG Image (*.png)")
            
            if save_path:
                self.current_result_image.save(save_path)
                QMessageBox.information(self, "Saved", f"Image saved successfully:\n{save_path}")

    def show_image_in_label(self, path, label, size):
        pixmap = QPixmap(path)
        scaled = pixmap.scaled(size.width() - 20, size.height() - 20, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled)
        label.setText("")

    def show_pil_image_in_label(self, pil_img, label, size):
        im_rgb = pil_img.convert("RGB")
        data = im_rgb.tobytes("raw", "RGB")
        qim = QImage(data, im_rgb.size[0], im_rgb.size[1], QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qim)
        scaled = pixmap.scaled(size.width() - 20, size.height() - 20, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled)
        label.setText("")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = StyleTransferApp()
    window.show()
    sys.exit(app.exec_())