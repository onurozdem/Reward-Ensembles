import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOTrainer, GRPOConfig
import re
import project_variables as pv


def get_reward_config(model_type):
    """Seçilen modele göre ödül fonksiyonu listesini döndürür."""

    base_rewards = [format_reward, accuracy_reward]

    if model_type == "BASE":
        print("--- Mod: (Base/Standard) ---")
        return base_rewards

    elif model_type == "MATH":
        print("--- Mod: (The Mathematician) ---")
        return [math_density_reward]

    elif model_type == "LOGIC":
        print("--- Mod: (The Logician) ---")
        return [reasoning_flow_reward]

    elif model_type == "STRICT":
        print("--- Mod: (The Strict Teacher) ---")
        return [repetition_penalty_reward, soft_length_reward]

    elif model_type == "GROUNDING":
        print("--- Mod: (The Strict Teacher) ---")
        return [grounding_reward]
    else:
        raise ValueError("Geçersiz Model Tipi")


def reasoning_flow_reward(completions, **kwargs):
    """nedensellik ödül fonksiyonu"""
    rewards = []
    # Mantıksal bağlaçlar listesi
    logical_connectors = [
        "çünkü", "bu nedenle", "dolayısıyla", "sonuç olarak",
        "buna göre", "ancak", "oysa", "fakat", "ilk olarak",
        "o halde", "varsayalım", "görülüyor ki"
    ]

    for completion in completions:
        # Sadece cevap kısmını al
        answer_part = completion.lower()

        # Bağlaç sayısını bul
        count = sum(1 for word in logical_connectors if word in answer_part)

        # 0-1 arası değer almasını sağlamak amaçlı 2 tane bulursa kesin 1
        score = min(1.0, count / 2.0)
        rewards.append(score)

    return rewards


def grounding_reward(prompts, completions, **kwargs):
    """soru ve üretilen cevabın kelimelerinin eşleşme oranı"""
    rewards = []

    # Dikkate alınmayacak etkisiz kelimeler (Stopwords)
    stopwords = {
        "bir", "ve", "ile", "bu", "şu", "o", "için", "ki", "de", "da",
        "ne", "nasıl", "neden", "mi", "mu", "mı", "mü", "olan", "olarak",
        "tarafından", "buna", "göre", "aşağıdaki", "hangisidir", "soru", "seçenekler"
    }

    for prompt, completion in zip(prompts, completions):
        # model cevabı
        answer_content = completion.lower()  # Tag yoksa hepsi

        # cevaptaki tekil kelimeler
        answer_words = set(re.findall(r'\w+', answer_content))

        # Sorudaki kelimeler
        prompt_segment = prompt.split("Soru:")[-1].lower() if "Soru:" in prompt else prompt[-300:].lower()

        prompt_words = set(re.findall(r'\w+', prompt_segment))

        # Stopwords'ü temizle
        key_words = prompt_words - stopwords

        # kelime yoksa belli bir sabit ata
        if not key_words:
            rewards.append(0.5)
            continue

        # eşleşen kelimeleri tespit eder
        common_words = key_words.intersection(answer_words)

        # oranlama
        coverage_ratio = len(common_words) / len(key_words)

        # skoru 0-1 arasına indirger ve tam puan almak için %30 unun eşleşmesi yeterli
        score = min(1.0, coverage_ratio * 3.3)

        rewards.append(score)

    return rewards


def math_density_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        answer_part = completion

        # Matematiksel karakterleri bul
        math_matches = re.findall(r'[\d+\-*/=<>^]', answer_part)

        # Hiç içerik yoksa 0
        if len(answer_part.strip()) == 0:
            rewards.append(0.0)
            continue

        # oranla
        density = len(math_matches) / len(answer_part)

        # 0.15 lik oran eşik değeri olarak 0-1 aralığında değer üretmek için
        score = min(1.0, density / 0.15)
        rewards.append(score)

    return rewards


def repetition_penalty_reward(completions, **kwargs):
    """
    tekrarlı kelime kullanım kontrolü
    """
    rewards = []
    for completion in completions:
        thinking_part = completion.strip()
        words = thinking_part.split()

        #kısa cü
        if len(words) < 10:
            rewards.append(0.5)
            continue

        # 3'lü kelime gruplarını (trigram) kontrol eder
        trigrams = set()
        repetitions = 0

        for i in range(len(words) - 2):
            trigram = tuple(words[i:i + 3])
            if trigram in trigrams:
                repetitions += 1
            else:
                trigrams.add(trigram)

        # Tekrar oranı ne kadar yüksekse ödül o kadar düşük
        repetition_ratio = repetitions / len(words)

        # 0-1 aralığında ödül
        score = max(0.0, 1.0 - (repetition_ratio * 5))
        rewards.append(score)

    return rewards


def soft_length_reward(completions, **kwargs):
    """dönen cevaptaki açıklama uzunluğu"""
    rewards = []
    target_length = 150  # İdeal token/kelime sayısı hedefi
    tolerance = 50  # Kabul edilebilir sapma

    for completion in completions:
        thinking_part = completion
        word_count = len(thinking_part.split())

        # Kelime sayısı 0 ise ceza
        if word_count == 0:
            rewards.append(0.0)
            continue

        # Basit bir "Mesafe Bazlı" ödül
        error = abs(word_count - target_length)
        score = max(0.0, 1.0 - (error / (target_length + tolerance)))

        rewards.append(score)

    return rewards

def format_prompt_for_gpt2(example, is_eval=False):
    """
            verilen veriyi belirlenen prompt yapısına dönüştürür
    """

    question_text = example.get('soru', "")

    #secenekleri şıklandırmak için değişkene ata ve sayısal şık değeri ver
    choices = example.get('secenekler', example.get('secenekler', []))

    choices_text = ""
    if choices.any():
        letters = ["1", "2", "3", "4", "5"]
        formatted_list = []
        for i, choice in enumerate(choices):
            if i < len(letters):
                formatted_list.append(f"{letters[i]}) {choice}")
        choices_text = "\n".join(formatted_list)

    # modele verilecek kullanıcı prompt yapısı oluşturulur
    if choices_text:
        final_user_content = f"\n Soru: {question_text}\n\nSeçenekler:\n{choices_text}\n\n Doğru Cevap:   \n Görev: Bu sorunun cevabının neden {example.get('cevap')} olduğunu açıklayan kısa bir mantık zinciri yaz. en son cevabını 'Cevap:' formatında ver. "
    else:
        final_user_content = question_text

    formatted_text = f"### Kullanıcı:\n{final_user_content}\n### Asistan:\n"

    #hesaplama adımında farklı bir dataframe yapısı var onun için kontrol
    if is_eval:
        example['prompt'] = formatted_text
        return example
    else:
        return {"prompt": formatted_text}

def accuracy_reward(completions, cevap, **kwargs):
    """doğruluk ödül fonksiyonu"""
    rewards = []
    for completion, gold_answer in zip(completions, cevap):
        # Cevap ile sabit bir cevap vermesi bekleniyor buun kontrolü
        match = re.search(r'(?:Cevap|Yanıt|Sonuç)?\s*:?\s*(\d)\s*$', completion.strip(), re.IGNORECASE)

        if match:
            pred = match.group(1).upper()
            if pred == gold_answer:
                rewards.append(1.0)  # Doğru
            else:
                rewards.append(0.0)  # Yanlış
        else:
            rewards.append(0.0)  # Format bozuk
    return rewards

def format_reward(completions, **kwargs):
    """"format üzerinden ödül fonksiyonu"""
    rewards = []
    pattern = r"Asistan:.*?"
    for completion in completions:
        # Model prompt'un devamını getirdiği için completion içinde closing tag arıyoruz
        match = re.search(pattern, "Asistan: " + completion, re.DOTALL)
        rewards.append(1.0 if match else 0.0)
    return rewards

def model_train(df_train):
    """modelin eğitim aşamları"""
    model_id = pv.base_model_id
    output_dir = pv.output_dir

    # Tokenizer Ayarları
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # GPT-2'de pad token yoktur, eos_token'ı atıyorum
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Modeli Yükle
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="mps"
    )

    # gelen dataframe i  dataset formatına dönüştür
    dataset = Dataset.from_pandas(df_train)
    dataset = dataset.map(format_prompt_for_gpt2)

    #lora ayarları
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["c_attn", "c_proj", "c_fc"]
    )

    #eğitim ayarları
    training_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=5e-7,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_completion_length=500,
        max_prompt_length=512,
        num_train_epochs=1,
        logging_steps=1,
        save_steps=100,
        fp16=False,
        bf16=True,
        max_grad_norm=0.1,
        report_to="wandb"
    )

    # her bir ödül fonskiyonu için ayrı eğitim işlemi gerçekleştiriliyor
    for reward_type in pv.reward_types:
        trainer = GRPOTrainer(
        model=model,
        reward_funcs=get_reward_config(reward_type),
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        )

        print("Eğitim başlıyor...")
        trainer.train()

        # Modeli kaydediyoruz
        trainer.save_model(f"{output_dir}/{reward_type}")
