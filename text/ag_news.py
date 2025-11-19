import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from googletrans import Translator
import torch
import torch.nn as nn
from torchtext.data import get_tokenizer
import streamlit as st

classes = {
    0: 'World',
    1: 'Sports',
    2: 'Business',
    3: 'Sci/Tech'
}


class ChecNews(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, x):
    x = self.emb(x)
    _, (h, c) = self.lstm(x)
    h = h[-1]
    x = self.lin(h)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('vocab_agnews.pth')
model = ChecNews(len(vocab))
model.load_state_dict(torch.load('model_agnews.pth', map_location=device))
model.to(device)
model.eval()


tokenizer = get_tokenizer('basic_english')

def change_audio(text):
    return [vocab[i] for i in tokenizer(text)]




translator =  Translator()


def news_model():
    st.title('AGNews Model')
    text = st.text_area('Пишите комментарий')

    if not text:
        st.info("Пишите комментарий.")

    else:
        st.write(text)


    if st.button('Определить текст'):
        translated_text_obj = translator.translate(text, dest='en')
        translated_text = translated_text_obj.text
        num_text = torch.tensor(change_audio(translated_text)).unsqueeze(0).to(device)


        with torch.no_grad():
            pred = model(num_text)
            result = torch.argmax(pred, dim=1).item()
            st.write({'answer': classes[result],
                    'translated': translated_text})


























