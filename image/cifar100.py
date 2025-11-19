import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st

class ChecCifarVgg(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2)
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 * 2 * 2, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 100)
    )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x





transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor()
])

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model_vgg2.pth")
clas_path = os.path.join(BASE_DIR, "cifar100_classes.pt")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ChecCifarVgg()
cifar10_classes = torch.load(clas_path)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()



def cifar_100():
    st.title('CIFAR_100')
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
                       f' class_name: {cifar10_classes[pred]}')




        except Exception as e:

            st.error(f"Ошибка: {e}")


