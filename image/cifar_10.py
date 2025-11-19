import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st

class ChecCifar(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((32,32)),
    transforms.ToTensor()
])




BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model (3).pth")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ChecCifar()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

class_names = ['airplane',
 'automobile',
 'bird',
 'cat',
 'deer',
 'dog',
 'frog',
 'horse',
 'ship',
 'truck']





def cifar_10_model():
    st.title('CIFAR_10')
    five_model = st.file_uploader('Выберите изображение', type=['png', 'jpg', 'jpeg', 'svg'])

    if not five_model:
        st.info('Загрузите изображение')

    else:
        st.image(five_model, caption='Загруженное изображение')


    if st.button('Определить картинку'):

        try:
            image_data = five_model.read()


            img = Image.open(io.BytesIO(image_data))
            img_tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                y_pred = model(img_tensor)
                pred = y_pred.argmax(dim=1).item()

            st.success(f'class_id:{pred},'
                       f' class_name: {class_names[pred]}')






        except Exception as e:

            st.error(f"Ошибка: {e}")