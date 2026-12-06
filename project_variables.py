base_model_id = "ytu-ce-cosmos/turkish-gpt2-large-750m-instruct-v0.1"

output_dir = "gpt2_grpo_results"

sample_number_per_subject = 10

remove_subjects=["İngilizce I",
                 "İngilizce II",
                 "Fransızca I",
                 "Fransızca II",
                 "Almanca I",
                 "Almanca II",
                 "Arapça I",
                 "Arapça II",
                 "Arapça III",]

filter_subjects = [
    #'Anatomi',
    'Bilgisayar ve Programlamaya Giriş',
    'Bilimsel Araştırma Yöntemleri',
    'Biyokimya',
    #'BİYOLOJİ KONU SORULARI',
    #'Ceza Hukuku',
    #'Ceza Hukukuna Giriş',
    #'Devlet Bütçesi',
    'Devre Analizi',
    #'Dış Ticaret İşlemlerinin Muhasebeleştirilmesi',
    'Elektrik Enerjisi İletimi ve Dağıtımı',
    'Elektrik Enerjisi Üretimi',
    'Elektrik Makinaları',
    'Enerji Analizi',
    'Enerji Tasarrufu',
    'Enerji Yönetimi ve Politikaları',
    #'Envarter ve Bilanço',
    #'Farmakoloji',
    #'Fıkıh',
    'Finans Matematiği',
    'Finansal Yönetim',
    'Finansal Yönetim I',
    #'Finansal Yönetim II (FIN292U)',
    'Fizik Konu Soruları',
    'FİZİK KONU SORULARI',
    'Fizyoloji',
    #'Genel Biyoloji I',
    #'Genel Biyoloji II',
    'Genel Kimya II',
    'Genel Matematik',
    'Genel Muhasebe',
    'Genel Muhasebe I',
    'Genel Muhasebe II',
    'Genel Vergi Hukuku',
    'Geometri',
    'GEOMETRİ KONU SORULARI',
    'Güç Sistemleri Analizi',
    #'Günümüz Fıkıh Problemleri',
    'Histoloji Embriyoloji',
    #'İktisada Giriş',
    #'İktisada Giriş I',
    #'İktisada Giriş II',
    'İletişim Araştırmaları',
    #'İslam Hukukuna Giriş',
    'İstatislik',
    'İstatislik I',
    'İstatislik II',
    'İşlem Tabloları',
    'KİMYA KONU SORULARI',
    'Klasik Mantık',
    #'Makro İktisat',
    'Mali Analiz',
    'Maliyet Analizleri',
    'Matematik',
    'Matematik I',
    'Matematik II',
    'MATEMATİK KONU SORULARI',
    'Matematiksel İktisat',
    #'METEOROLOJI II',
    'Mikrobiyoloji',
    'Para Teorisi',
    'Patoloji',
    'Sayısal Mantık',
    'Sembolik Mantık',
    #'Sosyal Bilimlerde Araştırma Yöntemleri',
    #'Sosyolojide Araştırma Yöntem ve Teknikleri',
    'Sözel Mantık',
    'Şirketler Muhasebesi',
    'Teknolojinin Bilimsel İlkeleri I',
    'Teknolojinin Bilimsel İlkeleri II',
    'Temel Bilgi Teknolojileri I',
    'Temel Bilgi Teknolojileri II',
    #'Temel Veteriner Biyokimya',
    #'Temel Veteriner Farmakoloji ve Toksikoloji',
    #'Temel Veteriner Fizyolojisi',
    #'Temel Veteriner Genetik',
    #'Temel Veteriner Histolojisi ve Embiyoloji',
    #'Temel Veteriner Mikrobiyoloji ve İmmunoloji',
    #'Temel Veteriner Parazitoloji',
    #'Temel Veteriner Patoloji',
    #'Tıbbi Cihaz ve Malzemeler',
    'Tıbbi İstatislik',
    #'Türk Vergi Sistemi',
    #'Uluslararası İktisat Politikası',
    #'Uluslararası İktisat Teorisi',
    #'Vergi Hukuku',
    #'Vergi uygulamaları',
    #'Yenilenebilir Enerji Kaynakları',
    'Yöneylem Araştırması II'
]

reward_types = ["BASE", "MATH", "LOGIC", "STRICT", "GROUNDING"]


LOGIC_KEYWORDS = [
    "buna göre", "dolayısıyla", "nedeniyle", "sonuç olarak",
    "hangisi çıkarılabilir", "ifade edilebilir", "yorumlanabilir",
    "karşılaştırıldığında", "farkı nedir", "ortak özelliği",
    "eğer", "ise", "takdirde", "varsayalım", "düşünülürse",
    "hesaplayınız", "kaçtır", "değeri nedir", "oranı"
]

MATH_SYMBOLS = [r'\+', r'=', r'%', r'/', r'\*', r'\^', r'\d+']  # r'-',  +, -, =, %, sayılar

# 2. Ezber Göstergeleri (Negative Signals)
# Bu kelimeler sorunun saf bilgi/ezber olduğunu işaret eder.
FACT_KEYWORDS = [
    "tarihinde", "yılında", "adıdır", "yazarı kimdir",
    "başkenti", "para birimi", "kurucusu", "hangi antlaşma", "biridir", "şağıdakilerden hangisi",
    "şağıdaki ifadelerden", "öntemlerden biridir", "yılları", "hangsisyle kurulmuştur", "hangisi yanlıştır",
    "hangisi doğrudur", "hangi yıllar", "yıllar", "kanun", "ticari", "yasa", "anlaşma", "hangisi yapılır", "hangi seçenekte"
    "tarih"
]