# Projeyi nasıl açıklayabilirim?

Bu not, kodu okuyarak ve uygulamayı deneyerek çalışman için hazırlandı. Kodu anladığını doğrulayan bir belge değildir; anlamadığın bölümleri teslimden önce birlikte incelemeliyiz.

## Problemimiz

Bir bankanın telefon kampanyasında müşteri vadeli mevduat teklifini kabul edecek mi? Hedef sütun `y`: `yes` kabul etti, `no` kabul etmedi. Bu bir **sınıflandırma** problemi; tahmin edilen şey sürekli bir tutar değil, iki sınıftan biri.

UCI'nin `bank-additional-full.csv` dosyasında 41.188 kayıt var. Bunların 4.640'ında cevap evet. Veri 2008–2010 dönemine ait olduğu için bugünün bankacılığına doğrudan genellenebileceğini iddia etmiyoruz.

## Neden duration kullanılmıyor?

`duration`, görüşmenin kaç saniye sürdüğünü söylüyor. Ama bizim tahmin anımız görüşmeden önce. Henüz bilinmeyen bir bilgiyi modele verirsek gerçek kullanımda elde edemeyeceğimiz bir avantaj yaratırız. Bu nedenle sütun orijinal veri tablosunda görülebilir fakat modelin 12 girdisi arasında yoktur.

`campaign`, mevcut/planlanan arama dahil temas sırasıdır; gelecekte yapılacak toplam arama sayısı girilmez. `previous` ve `poutcome` önceki kampanyalarla ilgilidir. `euribor3m`, o dönemin faiz ortamını temsil eder; uygulama güncel faiz verisi çekmez.

## Kodun akışı

| Bölüm | Ne yapıyor? |
| --- | --- |
| `pipeline.load_data()` | Orijinal CSV'yi `;` ayırıcıyla okur ve gerekli sütunları kontrol eder. |
| `pipeline.make_features()` | Yalnızca seçilen girdileri alır; kategorik `unknown` değerlerini eksik değere çevirir. |
| `pipeline.make_pipeline()` | Ön işleme adımlarını ve Random Forest modelini bir araya getirir. |
| `pipeline.train_and_evaluate()` | Veriyi böler, eğitim setinde öğrenir ve test setindeki gerçek sonuçları hesaplar. |
| `pipeline.grouped_importances()` | One-hot sütunların önemlerini asıl değişken adları altında toplar. |
| `reporting.evaluation_report()` | Eğitilmiş modelin sonuçlarını ve kullanılan veri dosyasının kimliğini raporlar. |
| `app.py` | Bu adımları altı sekme, grafikler ve tahmin formuyla gösterir. |

## Eğitim ve test neden ayrılıyor?

32.950 satır öğrenme, 8.238 satır değerlendirme için kullanılıyor. `stratify`, evet/hayır oranlarının iki kümede benzer kalmasını sağlıyor. `random_state=42`, aynı veri ve ortamla aynı ayrımı tekrar üretebilmemizi sağlıyor.

Test seti, modelin daha önce öğrenmediği kayıtlardaki başarısını ölçmek içindir. Doldurma değerlerini veya kategorileri bütün veriden öğrenip sonra ayırmak da test bilgisini öğrenmeye taşır. Bu yüzden Pipeline'ın `fit()` çağrısına yalnızca `X_train` ve `y_train` verilir. Test ve kullanıcı girdileri için yalnızca `predict()` / `predict_proba()` çağrılır.

Bu rastgele ayırma geleceğe yönelik bir performans garantisi değildir. Zaman sıralı bir değerlendirme ve başka bankalardan bağımsız veri, gerçek kullanım öncesinde ayrıca gerekir.

## İki temel ön işleme adımı

**Eksik değerleri doldurma:** CSV'de boş hücre yok, ancak bazı kategorik alanlardaki `unknown` bilinmeyen bilgiyi gösteriyor. Bu değerler, sadece eğitim setinde bulunan en sık kategoriyle dolduruluyor. `poutcome=nonexistent`, önceki kampanya olmadığını anlatan geçerli bir kategori olarak korunuyor. Sayısal alanlarda eksik değer yok; sayısal imputer bu veriyi değiştirmeyen bir koruma adımı.

**One-hot encoding:** Meslek gibi sırasız kategorileri sayıya çeviriyor. Örneğin iletişim kanalından ayrı 0/1 gösterge sütunları çıkıyor. Telefon ve cep telefonu arasında yapay bir büyüklük sırası oluşturulmuyor. Eğitimde görülmeyen bir kategori gelirse encoder yeniden öğrenmiyor; ilgili bilinen kategori sütunları sıfır oluyor.

## Neden standardizasyon yok?

Random Forest, değişkenleri eşiklere göre bölen ağaçlardan oluşuyor. Mesafeye göre çalışmadığı için yaş ve faiz oranının ölçekleri farklı diye standardizasyon gerekmiyor. kNN seçseydik mesafeleri etkileyen ölçek farkını düzeltmek ve ölçekleyiciyi yine yalnızca eğitimde öğrenmek gerekirdi.

## Neden Random Forest?

Doğrusal olmayan ilişkileri ve değişken etkileşimlerini yakalayabilen, derste izin verilen bir yöntem. Sabit ayarlar: 160 ağaç, en fazla 12 derinlik, yaprak başına en az 4 eğitim kaydı. `balanced_subsample`, azınlık sınıfına eğitim sırasında daha fazla ağırlık veriyor. Test setinin sınıf oranı değiştirilmiyor.

## Sonuçları nasıl yorumluyoruz?

| Ölçüt | Anlamı | Yerel sonuç |
| --- | --- | ---: |
| Accuracy | Tüm test kayıtlarının ne kadarı doğru? | %85,82 |
| Error rate | Tüm test kayıtlarının ne kadarı yanlış? | %14,18 |
| Precision (evet) | Evet dediğimiz müşterilerin ne kadarı gerçekten kabul etti? | %41,58 |
| Recall (evet) | Gerçek kabul edenlerin ne kadarını bulduk? | %63,90 |
| Balanced accuracy | İki sınıfın yakalanma oranlarının ortalaması | %76,25 |

Herkese hayır diyen yöntem %88,74 accuracy veriyor ama kabul edenleri hiç yakalayamıyor. Bizim modelimiz accuracy'de bu basit yöntemi geçmiyor; daha fazla kabul edeni bulmak için başka hataları göze alıyor. Bu ayrımı saklamadan gösteriyoruz. Hangi hata türünün daha maliyetli olduğunu söylemek için ayrıca kampanya maliyetleri gerekir.

Confusion matrix'te satırlar gerçek, sütunlar tahmin edilen sınıflardır. Alt soldaki hücre kaçırılan kabul edenleri, üst sağdaki hücre yanlış evet tahminlerini gösterir. Uygulama bu sayıları metinle de açıklar.

## Özellik önemi ne demek?

Eğitimdeki ağaçların bölünmelerinde hangi girdilerin daha fazla katkı verdiğini gösterir. En yüksek üç girdi bu sabit modelde `euribor3m`, `month`, `poutcome` oldu. Bunlar neden-sonuç kanıtı değildir. Kategorisi çok olan veya sürekli değerler alabilen değişkenlerin avantajlı görünebileceğini açıklıyoruz.

## Kendini kontrol et

1. Altı sekmeyi aç ve yanlarındaki açıklamaları kendi sözlerinle anlat.
2. Önceki temas sayısı 0 iken önceki sonucu success seç; formun neden reddettiğini açıkla.
3. Görüşme süresi tahmin formunda neden yok?
4. `fit()` ile `predict()` arasındaki fark ne?
5. Accuracy yüksekken recall neden düşük olabilir?
6. Importance sıralaması, bir değişkeni değiştirmenin müşteriyi ikna edeceğini kanıtlar mı?
7. Model sekmesinden JSON raporunu indir; veri boyutu, test satır sayısı ve confusion matrix toplamı birbiriyle tutarlı mı?

Güncel projeyi GitHub'a göndermesi ve son kontrolleri yapması için asistana izin verdin. Yayına alınacak sürüm tam klasör yapısını içermeli. Ders formu gönderimi ve kodu anlama kontrolü öğrenci tarafından tamamlanmalı; bunlar henüz tamamlandı olarak işaretlenmedi.
