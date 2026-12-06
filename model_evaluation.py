import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import project_variables as pv
import model as md



def calc_accuracy(pred_text, ground_truth):
    """cevap doğruluğu kontrolü"""
    clean_text = pred_text.split("</thinking>")[-1] if "</thinking>" in pred_text else pred_text
    match = re.search(r'(?:Cevap|Yanıt|Sonuç)?\s*:?\s*(\d+)', clean_text, re.IGNORECASE)
    if match:
        return 1.0 if int(match.group(1)) == int(ground_truth) else 0.0
    return 0.0

def calc_math_density(answer_text):
    """Matematiksel işlem yoğunluğu kontrol eder"""
    if not answer_text: return 0.0
    math_chars = len(re.findall(r'[\d+\-*/=<>^]', answer_text))
    # Her 100 karakterde 3 matematik sembolü varsa tam puan
    return min(1.0, (math_chars / len(answer_text)) * 3)


def calc_logic_flow(thinking_text):
    """Mantıksal bağlaç kullanımı kontorlü"""
    connectors = ["çünkü", "bu nedenle", "dolayısıyla", "o halde", "ancak", "buna göre"]
    count = sum(1 for w in connectors if w in thinking_text.lower())
    return min(1.0, count / 3.0)  # En az 3 bağlaç kullanan tam puan alır


def calc_format_compliance(full_text):
    """Format kurallarına uygunluk kontrolü"""
    return 1.0 if "Asistan:" in full_text else 0.0


def calc_grounding(thinking_text, question_text):
    """Konu ile ilişkililik kontrolü"""
    q_words = set(re.findall(r'\w{4,}', question_text.lower()))  # 4 harften uzun kelimeler
    t_words = set(re.findall(r'\w{4,}', thinking_text.lower()))
    if not q_words: return 1.0
    intersection = q_words.intersection(t_words)
    return min(1.0, len(intersection) / len(q_words) * 2.0)  # Yarısını kapsasa yeter


def run_evaluation_pipeline(test_df):
    results = []

    # Base model yükleme
    tokenizer = AutoTokenizer.from_pretrained(pv.base_model_id)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(pv.base_model_id, device_map="auto", torch_dtype=torch.float16)

    for reward_type in pv.reward_types:
        model_path = f"{pv.output_dir}/{reward_type}"
        print(f"\n>>> Değerlendiriliyor: {reward_type}")
        model = PeftModel.from_pretrained(base_model, model_path)
        model.eval()

        for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
            row = md.format_prompt_for_gpt2(row, is_eval=True)
            prompt = row['prompt']
            ground_truth = row['cevap']

            # cevap üretimi
            inputs = tokenizer(prompt, return_tensors="pt").to("mps")
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=256, pad_token_id=tokenizer.eos_token_id,
                                         do_sample=False)

            full_out = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Prompt kısmını al sadece
            generated_text = full_out[len(tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True)):]

            # cevap kısmını ayrıştır
            answer_content = ""
            if "Asistan:" in full_out:
                answer_content = full_out.split("Asistan:")[1]

            # Metrik Hesaplama her modeli kullanılan ödül fonksiyonları doğrultusunda değerlendirme
            metrics = {
                "Model": reward_type,
                "Accuracy": calc_accuracy(generated_text, ground_truth),
                "Format": calc_format_compliance(generated_text),
                "Math_Score": calc_math_density(answer_content),
                "Logic_Score": calc_logic_flow(answer_content),
                "Grounding": calc_grounding(answer_content, prompt)
            }
            results.append(metrics)

        #hafıza boşaltımı
        model.unload()

    return pd.DataFrame(results)


def select_best_models_for_merge(df_results):
    """baz ödül fonksiyonları, matematik alanında uzman ve mantık yürütme açısından en iyi skorlara sahip 3 model merge edilir"""

    # Özet tablo oluşturma
    summary = df_results.groupby("Model").mean()
    print("\n=== PERFORMANS KARNESİ ===")
    print(summary)

    selected_models = []
    weights = []

    # Base metirklerine göre
    anchor_model = summary['Accuracy'].idxmax()
    selected_models.append(anchor_model)
    weights.append(0.5)  # Ana modele %50 ağırlık
    print(f"\n[SEÇİM 1 - ANCHOR] {anchor_model} (En yüksek doğruluk: {summary.loc[anchor_model, 'Accuracy']:.2f})")

    # matematik alanında en iyisi
    remaining = summary.drop(index=anchor_model)
    if not remaining.empty:
        math_specialist = remaining['Math_Score'].idxmax()
        # Sadece Math skoru yüksek diye seçmeyelim, Accuracy de makul olmalı (>0.30 gibi)
        if remaining.loc[math_specialist, 'Accuracy'] > 0.3:
            selected_models.append(math_specialist)
            weights.append(0.3)  # Matematikçiye %30
            print(f"[SEÇİM 2 - MATH] {math_specialist} (Yüksek İşlem Yeteneği)")
            remaining = remaining.drop(index=math_specialist)

    # mantık alanında en iyisi
    if not remaining.empty:
        # Logic ve Format puanlarının ortalamasına bakalım
        remaining['Logic_Format_Avg'] = (remaining['Logic_Score'] + remaining['Format']) / 2
        logic_specialist = remaining['Logic_Format_Avg'].idxmax()

        selected_models.append(logic_specialist)
        weights.append(0.2)  # Mantıkçıya %20
        print(f"[SEÇİM 3 - LOGIC] {logic_specialist} (Yüksek Sözel Akış)")

    return selected_models, weights


def merge_and_save(base_model_id, selected_models, weights, output_dir):
    print(f"\n>>> BİRLEŞTİRME BAŞLIYOR: {selected_models} Ağırlıklar: {weights}")

    # Base Modeli Yükle
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)

    # Adaptörleri Hazırla
    # İlk seçilen model (Anchor) üzerine diğerlerini ekleyeceğiz
    first_model_name = selected_models[0]

    print(f"Base Model Yükleniyor: {first_model_name}")
    model = PeftModel.from_pretrained(base_model, output_dir + "/" + first_model_name, adapter_name="merged_adapter")

    # Diğerlerini ekliyoruz
    try:
        adapters_to_merge = [first_model_name]

        # Diğer adaptörleri yükle
        for i, m_name in enumerate(selected_models[1:], start=1):
            path = output_dir + "/" + m_name
            print(f"Ekleniyor: {m_name}")
            model.load_adapter(path, adapter_name=m_name)
            adapters_to_merge.append(m_name)

        # Ağırlıklı Birleştirme
        print("Ağırlıklar uygulanıyor...")
        model.add_weighted_adapter(
            adapters=adapters_to_merge,
            weights=weights,
            adapter_name="final_hybrid",
            combination_type="linear"
        )

        # Birleşmiş hali aktif et ve kaydet
        model.set_adapter("final_hybrid")
        model = model.merge_and_unload()

        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"işlem başarılı model kaydedildi: {output_dir}")

    except Exception as e:
        print(e)
        raise

