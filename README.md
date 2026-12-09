# IMDB Duygu Analizi – Transformer (Keras)
 
IMDB film yorumları veri seti üzerinde, Keras ile sıfırdan yazılmış Transformer tabanlı bir model kullanarak duygu analizi (olumlu / olumsuz) yapan proje.
 
## Sonuçlar
 
| Metrik | Değer |
|---|---|
| Validation accuracy | ~0.84 |
| Validation loss | ~0.38 |
 
Örnek tahminler:
 
| Yorum | Skor | Tahmin |
|---|---|---|
| `i do not like this movie, it is terrible` | 0.0005 | olumsuz |
| `An amazing film with brilliant acting and a beautiful story` | 0.9999 | olumlu |
 
## Model
 
- Embedding (10000 kelime, 64 boyut)
- 2 × Transformer bloğu (Multi-Head Attention, 4 kafa + Feed Forward + LayerNorm + residual)
- Padding maskesi (attention ve pooling `<PAD>` token'larını yok sayar)
- Global Average Pooling → Dropout → Dense (sigmoid)
 
## Ders örneğine göre yapılan düzeltmeler
 
1. **Tahmin fonksiyonu:** Kullanıcının yazdığı metin, eğitim verisiyle aynı formata çevrilmiyordu. Kelime indekslerine +3 kaydırma, başa `<START>` token'ı, bilinmeyen kelimeler için `<UNK>` ve noktalama temizliği eklendi. Önceden model örneğin `terrible` yerine `understand` kelimesini görüyordu.
2. **Kararlı eğitim:** Model bazı çalıştırmalarda %50 doğrulukta takılıyordu. Öğrenme oranı 1e-4'e düşürüldü, katman sayısı 2'ye indirildi, epoch 4 yapıldı ve sabit seed eklendi.
3. **Padding maskesi:** Kısa yorumlarda dizinin büyük kısmı `<PAD>` olduğu için kelimelerin etkisi kayboluyordu. Attention ve pooling katmanlarına mask eklendi.
 
## Kurulum ve çalıştırma
 
```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python imdb_transformer.py
```
 
Eğitim bittikten sonra İngilizce film yorumları yazarak tahmin alabilirsiniz. Çıkmak için boş bırakıp Enter'a basın.