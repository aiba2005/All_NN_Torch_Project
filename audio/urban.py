import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import torch
import torch.nn as nn
from torchaudio import transforms, datasets
import io
import torchaudio
import soundfile as sf
import streamlit as st
index_to_labels = ['air_conditioner',
 'car_horn',
 'children_playing',
 'dog_bark',
 'drilling',
 'engine_idling',
 'gun_shot',
 'jackhammer',
 'siren',
 'street_music']

class CheckUrban(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Dropout(0.3)
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 50)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        x = self.second(x)
        return x



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
transform = transforms.MelSpectrogram(
    sample_rate=22050,
    n_mels=64,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model_urban_vgg.pth")

max_len = 500
model = CheckUrban()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()


def change_audio(waveform, sample_rate):

    if waveform.ndim > 1 and waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    if sample_rate != 22050:
        new_sr = transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = new_sr(torch.tensor(waveform))

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        pad_amount = max_len - spec.shape[1]
        spec = torch.nn.functional.pad(spec, (0, pad_amount))

    return spec



def urban_audio():
    st.title('Urban Model')
    audio = st.audio_input('Запишите аудио', key='record_audio') or st.file_uploader('Загрузите аудио', type=["wav"], key='upload_audio')

    if not audio:
        st.info("Загрузите или запишите аудио.")

    else:
        st.audio(audio)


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
                "Индекс": pred,
                "Жанр": index_to_labels[pred]
            })




        except Exception as e:

            st.error(f"Ошибка: {e}")


