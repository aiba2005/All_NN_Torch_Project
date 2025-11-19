import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from googletrans import Translator
import torch
import torch.nn as nn
from torchtext.data import get_tokenizer
import streamlit as st



names = ['admiration', 'amusement', 'anger', 'annoyance', 'approval',
         'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
         'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
         'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism','pride',
         'realization', 'relief', 'remorse', 'sadness', 'surprise', 'neutral']


class EmotionClassifier(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 28)

  def forward(self, x):
    x = self.emb(x)
    _, (h, c) = self.lstm(x)
    h = h[-1]
    x = self.lin(h)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('emotion_vocab (1).pth')
model_emotion = EmotionClassifier(len(vocab))
model_emotion.load_state_dict(torch.load('model_emotion.pth', map_location=device))
model_emotion.to(device)
model_emotion.eval()


tokenizer = get_tokenizer('basic_english')

def change_emotion(text):
    return [vocab[i] for i in tokenizer(text)]



translator =  Translator()

def emotions_model():
    st.title('Emotions Model')
    text = st.text_area('Пишите комментарий')

    if not text:
        st.info("Пишите комментарий.")

    else:
        st.text(text)

    if st.button('Определить текст'):
            translated_text_obj =  translator.translate(text, dest='en')
            translated_text = translated_text_obj.text
            num_text = torch.tensor(change_emotion(translated_text)).unsqueeze(0).to(device)


            with torch.no_grad():
                pred = model_emotion(num_text)
                result = torch.argmax(pred, dim=1).item()
                st.write({'answer': names[result],
                        'translated': translated_text})

