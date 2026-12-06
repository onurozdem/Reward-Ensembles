import project_variables as pv
from huggingface_hub import login
import re
import pandas as pd


def sample_group(group):
    # her konudan varsa aynı sayıda örnek almak için
    return group.sample(n=min(len(group), pv.sample_number_per_subject), random_state=42)

def get_data(dataset_type):
    """ilgili veri setinin train ve test çekimi için genel bir fonksiyon"""
    #hugging face login bilgisi
    login(token="xxxxxxxx")

    splits = {'train': 'data/train-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet',
              'mmlu': 'data/mmlu-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/alibayram/turkish_mmlu/" + splits[dataset_type])

    return df

def get_subset_data(dataset):
    """veri sayısını düznelemek için train 1000 test 500"""
    # her konudan varsa 15 soru getirir yoksa olan sayı kadar getirir
    df_balanced = dataset.groupby('konu', group_keys=False).apply(sample_group)

    # Öğrenme sırasında konuları sıralı vermemek için alt kümeyi karıştıralım
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    return df_balanced


def calculate_reasoning_score(text):
    """
    verilen içeriğin çıkarımsallık puanını belirler
    """
    text = str(text).lower()
    score = 0

    # Mantıksal Bağlaçlar (+2 Puan)
    for word in pv.LOGIC_KEYWORDS:
        if word in text:
            score += 2

    # Matematiksel İfadeler (+1.5 Puan)
    math_matches = re.findall(r'|'.join(pv.MATH_SYMBOLS), text)
    if len(math_matches) > 0:
        # Sembol yoğunluğuna göre puan ekle (Logaritmik artış gibi düşünebiliriz)
        score += min(5, len(math_matches) * 1.5)

    # Soru Uzunluğu (Her 100 karakter 1+ Puan, 3 ile sınırlı)
    length_score = min(3, len(text) / 100)
    score += length_score

    # Ezber İfadeleri (-3 Puan)
    for word in pv.FACT_KEYWORDS:
        if word in text:
            score -= 5

    return score


def is_inferential(row, threshold=7):
    """
    Soru metni ve seçenekleri analiz edip eşiği geçip geçmediğine bakar.
    """
    # Sadece soruyu değil, seçeneklerin uzunluğunu da analize kattım
    q_text = row['soru']

    # Seçenekler uzun ve açıklayıcıysa bu bir reasoning işareti olaiblir
    choices_text = " ".join([str(c) for c in row['secenekler']])

    # Toplam metin üzerinden skor hesaplanır
    total_score = calculate_reasoning_score(q_text + " " + choices_text)

    return total_score, total_score >= threshold


