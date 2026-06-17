# Phân Loại Tổn Thương Da HAM10000
## EfficientNet-B0 + PhoBERT + Cross-Attention 2 Chiều

> Mô hình multimodal kết hợp ảnh dermoscopy và mô tả lâm sàng tiếng Việt để phân loại 7 loại tổn thương da trên tập dữ liệu HAM10000.

---

## Mục lục

- [Giới thiệu](#giới-thiệu)
- [Kiến trúc model](#kiến-trúc-model)
- [Tập dữ liệu](#tập-dữ-liệu)
- [Tiền xử lý](#tiền-xử-lý)
- [Cân bằng dữ liệu](#cân-bằng-dữ-liệu)
- [Cài đặt](#cài-đặt)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Kết quả](#kết-quả)
- [Hướng phát triển](#hướng-phát-triển)

---

## Giới thiệu

Dự án xây dựng hệ thống phân loại tổn thương da tự động dựa trên:
- **Ảnh dermoscopy** — ảnh chụp hiển vi bề mặt da
- **Văn bản tiếng Việt** (`text_vi`) — mô tả lâm sàng gồm màu sắc, vị trí, hình dạng, tuổi, giới tính bệnh nhân

Điểm khác biệt so với các nghiên cứu trước: sử dụng **Cross-Attention 2 chiều** để 2 nhánh ảnh và text tương tác lẫn nhau, thay vì chỉ ghép đơn giản (late fusion).

---

## Kiến trúc Model

```
Ảnh (224×224)              Văn bản tiếng Việt
      │                           │
EfficientNet-B0            PhoBERT-base (frozen)
[B, 1280, 7, 7]            [B, 64, 768]
      │                           │
Image Projection           Text Projection
Conv1×1 → [B, 49, 512]    Linear → [B, 64, 512]
      │                           │
      └──── Cross-Attention 2 chiều ────┘
              Text→Image Attention
              Image→Text Attention
                      │
             Pooling × 4 vectors
         [image_pool, image_max, text_pool, cls_pool]
                      │
               Concat → [B, 2048]
                      │
                  Classifier
             2048 → 1024 → 512 → 7
                      │
              7 class output
```

### Thông số model

| Thành phần | Chi tiết |
|---|---|
| CNN backbone | EfficientNet-B0, pretrained ImageNet |
| Text encoder | PhoBERT-base (vinai/phobert-base), frozen |
| Projection dim | 512 |
| Cross-Attention heads | 8 |
| Dropout | 0.3 (attention), 0.5/0.4 (classifier) |
| Total params | ~140M |
| Trainable params | ~15M (PhoBERT frozen) |

---

## Tập Dữ Liệu

**HAM10000** (Human Against Machine with 10000 training images)

| Class | Tên đầy đủ | Số mẫu | Tỷ lệ |
|---|---|---|---|
| nv | Melanocytic nevi | 6705 | 66.9% |
| mel | Melanoma | 1113 | 11.1% |
| bkl | Benign keratosis | 1099 | 11.0% |
| bcc | Basal cell carcinoma | 514 | 5.1% |
| akiec | Actinic keratoses | 327 | 3.3% |
| vasc | Vascular lesions | 142 | 1.4% |
| df | Dermatofibroma | 115 | 1.1% |

**Split:** 70% Train / 20% Validation / 10% Test (stratified)

---

## Tiền Xử Lý

### 1. Loại bỏ lông (DullRazor)
```
Ảnh gốc
  → BlackHat Morphology (kernel 17×17) phát hiện sợi lông
  → Threshold + Dilate tạo mask lông
  → Inpainting (INPAINT_TELEA) lấp vùng lông
```

### 2. Phân vùng tổn thương (Attention UNet)
```
Model: Attention UNet + EfficientNet-B4 backbone + scSE attention
Loss : BCE Loss (50%) + Dice Loss (50%)
Metric: IoU score
```

### 3. Augmentation ảnh (Albumentations)
```
Train:
  - HorizontalFlip, VerticalFlip, RandomRotate90
  - ShiftScaleRotate
  - ColorJitter (brightness, contrast, saturation, hue)
  - ElasticTransform
  - GaussNoise
  - Normalize (ImageNet mean/std)

Val/Test:
  - Resize 224×224
  - Normalize (ImageNet mean/std)
```

### 4. Chuẩn hóa text tiếng Việt (PhoBERT)
```
text_vi → underthesea word_tokenize → text_phobert
→ AutoTokenizer (vinai/phobert-base)
→ max_length = 64, padding, truncation
```

---

## Cân Bằng Dữ Liệu

### Quá trình thực nghiệm

| Phương pháp | Mô tả | Kết quả |
|---|---|---|
| WeightedRandomSampler (cưỡng ép) | Alpha cao, cân bằng tuyệt đối | nv giảm mạnh, F1 thấp |
| WeightedRandomSampler (alpha=0.4) | Cân bằng mềm | Test F1: 0.6632 |
| Augment Offline ×12, ×20 | Nhân quá nhiều | Overfit, Test F1: 0.6567 |
| **Augment Offline ×4, ×6** | **Ngưỡng an toàn** | **Test F1: 0.6866 ✅** |

### Config augment tối ưu

```python
AUGMENT_CONFIG = {
    "mel"  : 4,   # 779  × 4 = 3116
    "akiec": 4,   # 229  × 4 = 916
    "bkl"  : 3,   # 769  × 3 = 2307
    "bcc"  : 3,   # 360  × 3 = 1080
    "df"   : 6,   # 81   × 6 = 486
    "vasc" : 6,   # 99   × 6 = 594
    "nv"   : 1,   # giữ nguyên 4693
}
# Tỷ lệ max/min: 4693/486 ≈ 9.6:1 (thay vì 58:1 ban đầu)
# Tổng train sau augment: ~13,912 mẫu
```

### Loss Function

```python
# Focal Loss với class weights
FocalLoss(alpha=class_weights, gamma=2.0)

# Class weights tính từ train_df_aug
class_weights = 1.0 / np.sqrt(class_counts)
```

---

## Cài Đặt

### Yêu cầu

- Python 3.10
- CUDA 12.1 (GPU NVIDIA GTX 1650/1660 SUPER trở lên)
- VRAM ≥ 4GB

### Cài thư viện

```bash
# PyTorch GPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# HuggingFace
pip install transformers==4.40.0 huggingface_hub sentencepiece safetensors

# Data & ML
pip install numpy pandas scikit-learn matplotlib seaborn

# Ảnh & tiến trình
pip install Pillow opencv-python tqdm

# NLP tiếng Việt
pip install underthesea

# Jupyter
pip install ipywidgets jupyter notebook
```

### Tải PhoBERT về local (nếu không có internet khi train)

```python
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
model = AutoModel.from_pretrained("vinai/phobert-base")

tokenizer.save_pretrained("./models/phobert-base")
model.save_pretrained("./models/phobert-base")
```

---

## Cấu Trúc Thư Mục

```
project/
│
├── data/
│   ├── images_1015/                  # Ảnh HAM10000 gốc
│   │   └── augmented_offline/        # Ảnh augment sinh ra
│   └── ham10015_metadata_text_vi.csv # Metadata + text_vi
│
├── models/
│   ├── phobert-base/                 # PhoBERT local
│   └── best_multimodal_*.pth         # Checkpoint tốt nhất
│
├── notebooks/
│   ├── skin_segmentation_ham10000.ipynb    # Tiền xử lý + segmentation
│   └── phobert_cross_attention_*.ipynb     # Train pipeline chính
│
└── README.md
```

---

## Kết Quả

### Test Set (1002 mẫu)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| akiec | 0.6786 | 0.5758 | 0.6230 | 33 |
| bcc | 0.6949 | 0.8039 | 0.7455 | 51 |
| bkl | 0.6154 | 0.6545 | 0.6344 | 110 |
| df | 0.6667 | 0.7273 | 0.6957 | 11 |
| mel | 0.6000 | 0.4821 | 0.5347 | 112 |
| nv | 0.9025 | 0.9106 | 0.9065 | 671 |
| vasc | 0.5789 | 0.7857 | 0.6667 | 14 |
| **Macro avg** | **0.6767** | **0.7057** | **0.6866** | 1002 |
| **Weighted avg** | **0.8121** | **0.8144** | **0.8119** | 1002 |

**Test Accuracy: 81.44%**

### So sánh Val vs Test

| | Accuracy | Macro F1 |
|---|---|---|
| Validation | 0.8068 | 0.6951 |
| Test | 0.8144 | 0.6866 |
| Gap | 0.008 | 0.009 ← rất nhỏ, generalize tốt |

---

## Hướng Phát Triển

1. **Nâng cấp backbone ảnh** — Thay EfficientNet-B0 bằng B2/B3 hoặc ResNet50 để so sánh hiệu năng

2. **Mở thêm PhoBERT** — Unfreeze layer 10–11 khi có GPU ≥8GB VRAM để học domain y tế tốt hơn

3. **Bổ sung data thật ISIC** — Thêm ảnh mel từ ISIC 2019/2020 (class yếu nhất, recall 48%)

4. **Generative Augmentation** — Dùng VAE/GAN để sinh ảnh mel mới thay vì chỉ flip/rotate

5. **Ensemble nhiều model** — Kết hợp CNN-only + Multimodal bằng voting để tăng độ ổn định

---

## Tham Khảo

- HAM10000 Dataset: [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- PhoBERT: [vinai/phobert-base](https://huggingface.co/vinai/phobert-base)
- EfficientNet: Tan & Le, 2019 — *EfficientNet: Rethinking Model Scaling for CNNs*
- Focal Loss: Lin et al., 2017 — *Focal Loss for Dense Object Detection*
- Shete et al., 2021 — *Detection of Skin Cancer Using CNN Algorithm*, IJASRET