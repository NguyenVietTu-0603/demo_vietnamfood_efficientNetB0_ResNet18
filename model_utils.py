# model_utils.py
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import math
import os

# --- CẤU HÌNH ---
NUM_CLASSES = 10
# Tên file weights (đảm bảo file .pth nằm cùng thư mục hoặc chỉnh lại đường dẫn)
RESNET_PATH = 'best_resnet18.pth'
MOBILENET_PATH = 'best_mobilenetv2_custom.pth'

# --- 1. ĐỊNH NGHĨA KIẾN TRÚC MODEL (Phải giống hệt lúc train) ---

# 1.1 MobileNetV2 Custom Classes
class ConvBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True)
        )

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
        layers.extend([
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetV2_Custom(nn.Module):
    def __init__(self, num_classes=10):
        super(MobileNetV2_Custom, self).__init__()
        block = InvertedResidual
        input_channel = 32
        last_channel = 1280
        interverted_residual_setting = [
            [1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
            [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1],
        ]
        features = [ConvBNReLU(3, input_channel, stride=2)]
        for t, c, n, s in interverted_residual_setting:
            output_channel = c
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(block(input_channel, output_channel, stride, t))
                input_channel = output_channel
        features.append(ConvBNReLU(input_channel, last_channel, kernel_size=1))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(last_channel, num_classes),
        )
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = x.mean([2, 3])
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None: m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

# 1.2 ResNet18 Classes
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.5) 
        self.fc = nn.Linear(512*block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

def ResNet18(num_classes):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


# --- 2. THÔNG TIN MÓN ĂN (ENGLISH VERSION) ---
FOOD_INFO = {
    0: {
        "name": "Banh Cuon (Steamed Rice Rolls)",
        "desc": "Delicate, thin sheets of steamed fermented rice batter filled with seasoned ground pork and wood ear mushrooms. Served with Vietnamese pork sausage (Cha Que), bean sprouts, and a sweet-sour fish sauce dip.",
        "taste": "Silky, soft texture with savory pork filling and a light, refreshing dipping sauce."
    },
    1: {
        "name": "Banh Khot (Mini Savory Pancakes)",
        "desc": "A specialty of Vung Tau. Small, crispy, round pancakes made from rice flour and turmeric, topped with fresh shrimp and green onions. Eaten wrapped in herbs and dipped in fish sauce.",
        "taste": "Crunchy on the outside, soft on the inside, with the sweetness of shrimp and rich coconut milk flavor."
    },
    2: {
        "name": "Banh Mi (Vietnamese Baguette)",
        "desc": "A world-famous street food. A crispy baguette filled with savory ingredients like pate, cold cuts, pickled carrots, cucumber, and fresh cilantro.",
        "taste": "A perfect harmony of textures: crunchy crust, soft airy crumb, savory meat, sour pickles, and spicy chili."
    },
    3: {
        "name": "Banh Trang Nuong (Vietnamese Pizza)",
        "desc": "A popular street snack from Da Lat. Grilled rice paper topped with egg, green onions, dried shrimp, sausage, and cheese, cooked over charcoal.",
        "taste": "Crispy, smoky, and savory with a rich aroma of grilled egg and fried shallots."
    },
    4: {
        "name": "Bun Dau Mam Tom (Noodles with Tofu & Shrimp Paste)",
        "desc": "A rustic Northern dish served on a bamboo tray. Includes vermicelli blocks, crispy fried tofu, green rice pork nuggets (Cha Com), boiled pork, and the signature fermented shrimp paste with kumquat and chili.",
        "taste": "Bold, pungent, and savory. The strong aroma of shrimp paste (Mam Tom) is an acquired taste but addictive."
    },
    5: {
        "name": "Bun Rieu (Crab Noodle Soup)",
        "desc": "A vermicelli soup featuring a tomato-based broth made with freshwater crab paste, fried tofu, and blood pudding. The broth has a beautiful red-orange color from tomatoes and crab roe.",
        "taste": "Tangy from rice vinegar, savory-sweet from crab, and light yet flavorful."
    },
    6: {
        "name": "Canh Chua (Sweet & Sour Soup)",
        "desc": "A classic Southern soup made with fish (snakehead or catfish), tamarind, pineapple, elephant ear stalks, bean sprouts, and rice paddy herbs.",
        "taste": "A refreshing balance of sweet and sour flavors, perfect for hot weather."
    },
    7: {
        "name": "Goi Cuon (Fresh Spring Rolls)",
        "desc": "A fresh and healthy appetizer. Rice paper rolls filled with shrimp, boiled pork, vermicelli, and fresh herbs. Served with a peanut dipping sauce or fermented anchovy sauce.",
        "taste": "Fresh, light, and healthy. The chewy rice paper complements the sweet shrimp and aromatic herbs."
    },
    8: {
        "name": "Mi Quang (Quang Style Noodles)",
        "desc": "A specialty from Central Vietnam (Quang Nam - Da Nang). Thick yellow turmeric noodles served with shrimp, pork, quail eggs, and a small amount of concentrated broth, topped with toasted peanuts and sesame rice crackers.",
        "taste": "Rich and savory broth, crunchy peanuts and crackers, with a fragrant aroma of peanut oil."
    },
    9: {
        "name": "Pho (Beef Noodle Soup)",
        "desc": "Vietnam's national dish. Flat rice noodles served in a clear, aromatic beef bone broth simmered for hours with cinnamon, star anise, and ginger. Topped with tender beef slices.",
        "taste": "Deeply savory and sweet from bones, aromatic with herbs, warm and comforting."
    }
}

# --- 3. CÁC HÀM TIỆN ÍCH ---

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def load_both_models():
    device = torch.device("cpu") # Web chạy CPU
    
    # 1. Load ResNet18
    print("Loading ResNet18...")
    resnet = ResNet18(num_classes=NUM_CLASSES)
    try:
        if os.path.exists(RESNET_PATH):
            resnet.load_state_dict(torch.load(RESNET_PATH, map_location=device))
            print("✅ ResNet18 loaded.")
        else:
            print(f"⚠️ Không tìm thấy file {RESNET_PATH}")
    except Exception as e:
        print(f"❌ Lỗi load ResNet: {e}")
    resnet.eval()

    # 2. Load MobileNetV2
    print("Loading MobileNetV2...")
    mobilenet = MobileNetV2_Custom(num_classes=NUM_CLASSES)
    try:
        if os.path.exists(MOBILENET_PATH):
            mobilenet.load_state_dict(torch.load(MOBILENET_PATH, map_location=device))
            print("✅ MobileNetV2 loaded.")
        else:
            print(f"⚠️ Không tìm thấy file {MOBILENET_PATH}")
    except Exception as e:
        print(f"❌ Lỗi load MobileNet: {e}")
    mobilenet.eval()

    return resnet, mobilenet

def predict_with_both_models(resnet_model, mobilenet_model, image_path):
    try:
        # Xử lý ảnh
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0)
        
        # --- 1. ResNet Prediction ---
        with torch.no_grad():
            res_out = resnet_model(img_tensor)
            res_probs = torch.nn.functional.softmax(res_out[0], dim=0)
            res_conf, res_idx = torch.max(res_probs, 0)
            
        res_info = FOOD_INFO.get(res_idx.item(), {
            "name": "Unknown", "desc": "N/A", "taste": "N/A"
        })
        
        # --- 2. MobileNet Prediction ---
        with torch.no_grad():
            mob_out = mobilenet_model(img_tensor)
            mob_probs = torch.nn.functional.softmax(mob_out[0], dim=0)
            mob_conf, mob_idx = torch.max(mob_probs, 0)
            
        mob_info = FOOD_INFO.get(mob_idx.item(), {
            "name": "Unknown", "desc": "N/A", "taste": "N/A"
        })
        
        # --- 3. Ensemble (So sánh độ tin cậy) ---
        if res_conf.item() > mob_conf.item():
            best_model_name = "ResNet18"
            best_info = res_info
            best_conf = res_conf.item()
        else:
            best_model_name = "MobileNetV2"
            best_info = mob_info
            best_conf = mob_conf.item()

        # --- TRẢ VỀ KẾT QUẢ (Đúng cấu trúc app.py cần) ---
        return {
            "best": {
                "info": best_info,           # <--- Key 'info' quan trọng này đã được thêm lại
                "confidence": best_conf,
                "model_name": best_model_name
            },
            "resnet": {
                "info": res_info,
                "confidence": res_conf.item()
            },
            "mobilenet": {
                "info": mob_info,
                "confidence": mob_conf.item()
            }
        }

    except Exception as e:
        print(f"Prediction Error: {e}")
        return None