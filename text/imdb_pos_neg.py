import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from googletrans import Translator
from pydantic import BaseModel
import torch
import torch.nn as nn
from torchtext.data import get_tokenizer
import streamlit as st


classes = {
    0: 'negative',
    1: 'positive',
}


class CheckIMDB(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 2)

  def forward(self, x):
    x = self.emb(x)
    _, (h, c) = self.lstm(x)
    h = h[-1]
    x = self.lin(h)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('vocab_IMDB.pth')
model = CheckIMDB(len(vocab))
model.load_state_dict(torch.load('model_IMDB.pth', map_location=device))
model.to(device)
model.eval()


tokenizer = get_tokenizer('basic_english')

def change_audio(text):
    return [vocab[i] for i in tokenizer(text)]



class TextSchema(BaseModel):
    word: str

translator =  Translator()

def imdb_model():
    st.title('IMDB Model')
    text = st.text_area('Пишите комментарий')

    if not text:
        st.info("Пишите комментарий.")

    else:
        st.text(text)


    if st.button('Определить текст'):
            translated_text_obj = translator.translate(text, dest='en')
            translated_text = translated_text_obj.text
            num_text = torch.tensor(change_audio(translated_text)).unsqueeze(0).to(device)


            with torch.no_grad():
                pred = model(num_text)
                result = torch.argmax(pred, dim=1).item()
                st.write({'answer': classes[result],
                        'translated': translated_text})

