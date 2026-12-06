# Reward-Ensembles

## Çalışma Kapsamı
GRPO’da standartta kullanılan ödül fonksiyonu “doğruluk” ve “format” bileşenlerinden oluşur.

Buna alternatif 4 ödül fonksiyonu tasarlanacaktır.

Bu fonksiyonlarla 5 model eğitilecektir.

En iyileri merge edilecektir.

Tüm modeller karşılaştırılacaktır.

Veri kümesi olarak https://huggingface.co/datasets/alibayram/turkish_mmlu içinden bir alt küme oluşturunuz (Grpo’nun amacına uygun: bilgi ağırlıklı olmayan, çıkarım vb. ağırlıklı olan).

En az 1000 soru ile eğitim, 500 soru ile test ediniz.

Eğitilecek base model: 
https://huggingface.co/ytu-ce-cosmos/turkish-gpt2-large-750m-instruct-v0.1 

## Requirements
Proje Python 3.12.12 versiyonunda geliştirilmiştir. Gerekli kütüphanelerin kurulumu için: 

`pip install -r req.txt`

## Çalıştırma
projenin ana dizininde `python main.py` ile tetiklenmektedir.

## Dosya Yapısı
```
/gpt2_grpo_results
/rapor 
.gitignore
main.py
model.py
model_evaluation.py
process_data.py
project_variables.py
README.md
req.txt
```

## Rapor
/rapor dizini altında bulunmaktadır

