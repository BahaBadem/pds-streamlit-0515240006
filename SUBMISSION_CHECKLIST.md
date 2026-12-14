# Yayın ve teslim kontrol listesi

Bu liste tamamlanan kod ile henüz insan kontrolü gerektiren adımları ayırır. Otomatik kontroller, gerçek tarayıcı kontrolünün veya ders formu gönderiminin yerine geçmez.

## Şu an doğrulananlar

- [x] Altı sekmeli uygulama, kaynak veri, açıklamalar, ön işleme ve model hazır.
- [x] Eğitim/test ayrımı, eğitimde öğrenilen dönüşümler ve aynı pipeline ile tahmin kontrol edildi.
- [x] Model/CSV değişince önbelleğin yenilenmesi ve eksik dosyada anlaşılır başlangıç hatası kontrol edildi.
- [x] 13 otomatik test geçti.
- [x] `python scripts/check_project.py`: 10 yerel kontrol geçti.
- [x] Değerlendirme raporunun veri ve model koduyla aynı sürüme ait olduğu doğrulandı.
- [x] Öğrenci uygulamanın `http://localhost:8501` adresinde açıldığını bildirdi.
- [x] Asistanın gerçek masaüstü tarayıcı kontrolü: IPv6 adresi `http://[::1]:8501` ile tamamlandı. Altı sekme, grafik değişimi, geçerli/geçersiz tahmin, CSV/JSON indirme doğrulandı; ölçüt kartlarındaki kırpılma düzeltildi.
- [ ] Yayın URL'si, anonim erişim ve ders formu gönderimi.

## Yönergeyle eşleştirme

| Alan | Puan | Projede karşılığı |
| --- | ---: | --- |
| Konu, veri, problem | 3 | Data sekmesi: anlamlı problem, kaynak, hedef, girdiler, sınıf dağılımı |
| Görselleştirme | 7 | Charts: histogram, box plot, scatter ve yanlarındaki açıklamalar |
| Ön işleme | 7 | Preparation: unknown/imputation ve one-hot önce/sonra, ölçek kontrolü |
| Özellik önemi | 6 | Importance: eğitimden RF önemleri, sıralı tablo, grafik ve yorum |
| Model | 8 | Model: sabit ayrım, Pipeline, RF gerekçesi, accuracy/error ve ek ölçütler |
| Tahmin arayüzü | 5 | Predict: 12 girdi, tutarlılık kontrolü, sonuç ve görünür test ölçütleri |
| GitHub ve yayın | 4 | Public depo mevcut; tam güncel dosyaların push edilmesi ve yayın doğrulaması bekliyor |

Bu tablo puan garantisi değildir; değerlendirme öğretim elemanına aittir.

## 1. Son yerel kontrol

Uygulama zaten çalışıyorsa açık Terminal'i koru. Yeniden başlatmak gerektiğinde proje klasöründen:

```bash
zsh run_app.command
```

- [x] Data: veri önizlemesi ve hedef dağılımı gerçek ekranda; tür/özet tabloları AppTest'te doğrulandı.
- [x] Charts: histogram değişkeni gerçek ekranda değiştirildi; üç grafik yüklendi ve açıklamalar görüldü.
- [x] Preparation: doldurma ve encoding önce/sonra tabloları ile ölçekleme kararı açıldı.
- [x] Importance: sıralı tablo/grafik ve CSV indirme çalışıyor; dosyada 12 girdi var ve önemler toplamı 1.
- [x] Model: accuracy/error, karşılaştırma, confusion matrix ve JSON indirme çalışıyor; JSON yerel değerlendirme raporuyla eşleşiyor.
- [x] Predict: sonuç geliyor; önceki temas 1 ve sonuç nonexistent çelişkisi reddedildi, temas 0'a düzeltilince yeniden sonuç üretildi.
- [ ] Telefon genişliğinde sekmeler, tablolar ve form kullanılabiliyor.

## 2. GitHub'a güncel sürümü gönder

Depo: https://github.com/BahaBadem/pds-streamlit-0515240006

Öğrenci, güncel projeyi asistanın GitHub'a göndermesini istedi. Terminaldeki ağ kısıtı nedeniyle mevcut uzak geçmiş korunarak GitHub web arayüzünden normal commitler oluşturuluyor. Ders formunu öğrenci gönderecek.

- [x] Proje dosyalarının tamamı doğru GitHub deposunda; 21 dosyanın Git blob kimlikleri yerel içerikle eşleşti.
- [x] `project_state.py`, `reporting.py`, `pipeline.py` ve `app.py` birlikte gönderildi.
- [x] `data/bank-additional-full.csv` uzak depoda var ve yerel dosyayla birebir aynı.
- [x] `.streamlit/config.toml`, `requirements.txt`, `scripts/`, `tests/` ve README var.
- [x] `reports/evaluation.json` en son model koduyla üretilmiş.
- [x] Sanal ortam ve geçici klasörler kaynaklara eklenmedi.

## 3. Streamlit Community Cloud'a yayınla

https://share.streamlit.io/

1. Kendi hesabınla giriş yap.
2. Create app → mevcut GitHub uygulamasından dağıtım seçeneğini aç.
3. Repository: `BahaBadem/pds-streamlit-0515240006`.
4. Branch: `main`; main file path: `app.py`.
5. Advanced settings'te Python `3.13` seç. Uygulama için secret gerekmiyor.
6. Deploy'a bas; hata olursa Cloud logundaki asıl hata üzerinden düzelt.

- [ ] Altı sekme yayın ortamında açılıyor.
- [ ] Yayın ortamında tahmin sonucu alınabiliyor.
- [ ] Yeni gizli/özel pencerede giriş yapmadan uygulama açılıyor ve tahmin yapılabiliyor.
- [ ] Gerçek yayın URL'si README'deki **Live Streamlit app** alanına yazıldı.
- [ ] README güncellemesi öğrenci tarafından push edildi.
- [ ] `python scripts/check_project.py --submission` bekleyen URL bildirmiyor.

## 4. Kodu anlama ve son teslim — öğrenci

- [ ] `PROJECT_EXPLANATION_TR.md` ile kodu okuyup bilmediğim yerleri çalıştım.
- [ ] duration neden yok, fit/predict farkı, leakage, sınıf dengesizliği ve ölçütleri açıklayabiliyorum.
- [ ] README'deki AI Use Statement gerçekte yapılan yardım ve kendi kontrolümü doğru anlatıyor.
- [ ] https://forms.gle/ofh8L9KMJic74CRS9 formuna ad, soyad, öğrenci numarası, public depo ve çalışan uygulama URL'sini girdim.
- [ ] Formu **18 Aralık 2026, 23.59** öncesinde gönderdim ve gönderim onayını gördüm.
- [ ] Teslimden sonra depoyu değiştirmeyeceğim; uygulamayı ve public depoyu en az **18 Ocak 2027** tarihine kadar erişilebilir tutacağım.
