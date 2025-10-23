import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
import pandas as pd
import cv2
import librosa
import numpy as np
from vit_pytorch import ViT
from transformers import ASTFeatureExtractor, ASTModel
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score
from torch.cuda.amp import autocast, GradScaler
from torch.nn import functional as F
import argparse

# Парсер аргументов для ablation study
parser = argparse.ArgumentParser(description="MTL Ablation Study parameters")
parser.add_argument('--use_audio', type=bool, default=True, help='Использовать аудио-модальность')
parser.add_argument('--use_video', type=bool, default=True, help='Использовать видео-модальность')
parser.add_argument('--use_fusion', type=bool, default=True, help='Использовать fusion attention')
parser.add_argument('--use_regression', type=bool, default=True, help='Использовать регрессию интенсивности')
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss


class MoseiDatasetMTL(Dataset):
    def __init__(self, csv_file, base_video_path, base_audio_path, transform_video=None):
        self.data = pd.read_csv(csv_file, on_bad_lines='skip')
        self.transform_video = transform_video
        self.feature_extractor = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
        self.emotions = ['happy', 'sad', 'anger', 'surprise', 'disgust', 'fear']
        self.base_video_path = base_video_path
        self.base_audio_path = base_audio_path

    def __len__(self):
        return len(self.data)

    def _load_video_frame(self, video_file_path):
        cap = cv2.VideoCapture(video_file_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Не удалось открыть видео {video_file_path}")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count == 0:
            cap.release()
            raise RuntimeError(f"Видео {video_file_path} содержит 0 кадров")

        frame_idx = np.random.randint(0, min(25, frame_count))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Не удалось загрузить кадр из видео {video_file_path}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.transform_video:
            frame = self.transform_video(frame)
        return frame

    def _load_audio(self, audio_file_path):
        y, sr = librosa.load(audio_file_path, sr=16000)
        audio_input = self.feature_extractor(y, sampling_rate=sr, return_tensors="pt")
        return audio_input

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        video_filename = f"{row['video']}.mp4"
        audio_filename = f"{row['video']}.wav"

        video_path = os.path.join(self.base_video_path, video_filename)
        audio_path = os.path.join(self.base_audio_path, audio_filename)

        # Загружаем модальности, если они включены
        frame = None
        if args.use_video:
            try:
                frame = self._load_video_frame(video_path)
            except Exception as e:
                print(e)
                frame = torch.zeros((3,224,224))  # Заглушка, если видео нет

        audio_input = None
        if args.use_audio:
            try:
                audio_input = self._load_audio(audio_path)
            except Exception as e:
                print(e)
                # В случае отсутствия аудио создаём фейковое пустое тензорное значение
                audio_input = {"input_values": torch.zeros((1, 16000))}

        label_idx = int(np.argmax([row[emo] for emo in self.emotions]))
        label_tensor = torch.tensor(label_idx).long()
        intensity_tensor = torch.tensor(row[self.emotions[label_idx]]).float()

        return frame, audio_input, label_tensor, intensity_tensor


transform_video = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


class AttentionFusion(nn.Module):
    def __init__(self, dim_audio, dim_video):
        super().__init__()
        self.query = nn.Linear(dim_video, dim_video)
        self.key = nn.Linear(dim_audio, dim_video)
        self.value = nn.Linear(dim_audio, dim_video)
        self.softmax = nn.Softmax(dim=-1)
        self.out = nn.Linear(dim_video, dim_video)

    def forward(self, video_feat, audio_feat):
        q = self.query(video_feat).unsqueeze(1)  # (B, 1, D)
        k = self.key(audio_feat).unsqueeze(2)    # (B, D, 1)
        v = self.value(audio_feat).unsqueeze(1)  # (B, 1, D)
        attn_weights = self.softmax(torch.bmm(q, k))  # (B,1,1)
        fused = attn_weights * v           # (B,1,D)
        fused = fused.squeeze(1)           # (B,D)
        output = self.out(fused)
        return output


class MultiTaskModel(nn.Module):
    def __init__(self, num_classes=6, use_audio=True, use_video=True, use_fusion=True, use_regression=True):
        super().__init__()
        self.use_audio = use_audio
        self.use_video = use_video
        self.use_fusion = use_fusion
        self.use_regression = use_regression

        if use_video:
            self.vit = ViT(
                image_size=224,
                patch_size=16,
                num_classes=512,
                dim=512,
                depth=6,
                heads=8,
                mlp_dim=1024,
                dropout=0.1,
                emb_dropout=0.1
            )
        else:
            self.vit = None

        if use_audio:
            self.ast = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
            parameters = list(self.ast.parameters())
            freeze_upto = int(0.5 * len(parameters))
            for param in parameters[:freeze_upto]:
                param.requires_grad = False
            self.ast_proj = nn.Linear(self.ast.config.hidden_size, 512)
        else:
            self.ast = None
            self.ast_proj = None

        if use_fusion:
            self.fusion = AttentionFusion(dim_audio=512, dim_video=512)
        else:
            self.fusion = None

        self.classifier = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(p=0.4),
            nn.Linear(512, num_classes)
        )

        if use_regression:
            self.regressor = nn.Sequential(
                nn.LayerNorm(512),
                nn.Dropout(p=0.4),
                nn.Linear(512, 1),
                nn.Sigmoid()
            )
        else:
            self.regressor = None

    def forward(self, video, audio_input):
        batch_size = video.shape[0] if video is not None else next(iter(audio_input.values())).shape[0]

        if self.use_video:
            video_feat = self.vit(video)
        else:
            video_feat = torch.zeros((batch_size, 512), device=device)

        if self.use_audio:
            audio_input = {k: v.to(device) for k, v in audio_input.items()}
            ast_outputs = self.ast(**audio_input)
            audio_feat = ast_outputs.last_hidden_state.mean(dim=1)
            audio_feat = self.ast_proj(audio_feat)
        else:
            audio_feat = torch.zeros((batch_size, 512), device=device)

        if self.use_fusion and self.fusion is not None:
            fused_feat = self.fusion(video_feat, audio_feat)
        else:
            # Без fusion просто суммируем признаки
            fused_feat = video_feat + audio_feat

        logits = self.classifier(fused_feat)

        if self.use_regression and self.regressor is not None:
            intensity = self.regressor(fused_feat).squeeze(1)
        else:
            intensity = None

        return logits, intensity


def collate_fn_mtl(batch):
    frames, audio_inputs, labels, intensities = zip(*batch)
    if args.use_video:
        frames = torch.stack(frames)
    else:
        frames = None
    if args.use_audio:
        input_values = torch.stack([ai["input_values"].squeeze(0) for ai in audio_inputs])
        audio_batch = {"input_values": input_values}
    else:
        audio_batch = None
    labels = torch.stack(labels)
    intensities = torch.stack(intensities)
    return frames, audio_batch, labels, intensities


# Пути
train_csv_local = "/CMU-MOSEI/Data_Train_modified.csv"
val_csv_local = "/CMU-MOSEI/Data_Val_modified.csv"
video_base_path = "/CMU-MOSEI/Video/Combined"
audio_base_path = "/CMU-MOSEI/Audio/WAV_16000"

train_dataset = MoseiDatasetMTL(train_csv_local, video_base_path, audio_base_path, transform_video=transform_video)
val_dataset = MoseiDatasetMTL(val_csv_local, video_base_path, audio_base_path, transform_video=transform_video)

labels_list = [int(np.argmax(row)) for row in train_dataset.data[['happy', 'sad', 'anger', 'surprise', 'disgust', 'fear']].values]
class_weights = compute_class_weight(class_weight='balanced', classes=np.arange(6), y=labels_list)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
sample_weights = [class_weights[label] for label in labels_list]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler, num_workers=8, collate_fn=collate_fn_mtl, pin_memory=True)

model = MultiTaskModel(num_classes=6, use_audio=args.use_audio, use_video=args.use_video, use_fusion=args.use_fusion, use_regression=args.use_regression).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
criterion_class = FocalLoss(gamma=2.0, weight=class_weights_tensor)
criterion_reg = nn.MSELoss()
scaler = GradScaler()
epochs = 3

for epoch in range(epochs):
    model.train()
    loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_intensities_pred = []
    all_intensities_true = []

    for video, audio_input, labels, intensities in loop:
        if args.use_video:
            video = video.to(device)
        if args.use_audio:
            labels = labels.to(device)
            intensities = intensities.to(device)

        optimizer.zero_grad()
        with autocast():
            outputs_class, outputs_reg = model(video, audio_input)
            loss_class = criterion_class(outputs_class, labels)
            if args.use_regression and outputs_reg is not None:
                loss_reg = criterion_reg(outputs_reg, intensities)
                loss = loss_class + 0.5 * loss_reg
            else:
                loss = loss_class

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        loop.set_postfix(loss=running_loss / (loop.n + 1))

        preds = outputs_class.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        if args.use_regression and outputs_reg is not None:
            all_intensities_pred.extend(outputs_reg.detach().cpu().numpy())
            all_intensities_true.extend(intensities.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    reg_mse = 0
    if args.use_regression and len(all_intensities_pred) > 0:
        reg_mse = np.mean((np.array(all_intensities_pred) - np.array(all_intensities_true)) ** 2)
    print(f"Epoch {epoch + 1} accuracy: {accuracy:.4f}, F1-score: {f1:.4f}, Intensity MSE: {reg_mse:.4f}")

    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, f"model_epoch_{epoch + 1}.pth")
    print(f"Model saved to model_epoch_{epoch + 1}.pth")

print("Обучение завершено")
