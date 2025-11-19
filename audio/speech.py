import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from torchaudio import transforms, datasets
import io
import torchaudio
import soundfile as sf
import streamlit as st

class CheckAudio(nn.Module):
    def __init__(self, num_classes=35):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 35),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        x = self.second(x)
        return x



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model_auido.pth")
clas_path = os.path.join(BASE_DIR, "label_auido.pth")

classes = torch.load(clas_path)
index_to_labels = {ind: lab for ind, lab in enumerate(classes)}
model = CheckAudio()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()
transform = transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64,
)

max_len = 100

def change_audio(waveform, sample_rate):
    if sample_rate != 16000:
        new_sr = transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = new_sr(torch.tensor(waveform))

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        pad_amount = max_len - spec.shape[1]
        spec = torch.nn.functional.pad(spec, (0, pad_amount))

    return spec



def detect_audio():
    st.title('SpeechCommands Model')

    audio = st.audio_input('Запишите аудио') or st.file_uploader('Загрузите аудио', type=["wav"])
    if not audio:
        st.info("Загрузите или запишите аудио.")


    if st.button('Определить аудио'):
        try:
            data = audio.read()



            wf, sr = torchaudio.load(io.BytesIO(data), backend="sox_io")
            wf = torch.tensor(wf).T


            spec = change_audio(wf, sr).unsqueeze(0).to(device)

            with torch.no_grad():
                y_pred = model(spec)
                pred = torch.argmax(y_pred, dim=1).item()


            st.write({
                "index": pred,
                "class_name": index_to_labels[pred]
            })




        except Exception as e:

            st.error(f"Ошибка: {e}")
    # detect_audio()