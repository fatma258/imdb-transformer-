"""
Amaç:
    -Bu projenin amacı IMDB film yorumları veri setini kullanarak
    metin duygu analizi (sentiment analysis) problemini Transformers mimarisi ile gerçekleştirmek.
    -Transformer tabanlı bir model oluşturacağız, verilen bir film yorumunun olumlu mu yoksa olumsuz mu olduğunu tahmin edeceğiz.

Veri Seti açıklaması (IMDB):
    -Toplam 50000 film yorumu (25000 train + 25000 test)
    -Etiketler : 0 (olumsuz) ve 1 (olumlu)
    -Veriler sayısal indeks formatında, kelime tokenları doğrudan rakamlarla temsil edilir.
    -IMDB veri seti duygusal analiz çalışmaları için benchmark niteliğindedir.

Akış Şeması: Plan / Program
    1.Gerekli kütüphanelerin yüklenmesi ve içe aktarılması
    2.IMDB veri setinin sayısal formatta içe alınması
    3.Padding uygulayarak dizilerin uzunluklarının eşitlenmesi
    4.Sayısal dizilerin tekrar metne çevrilmesi için kelime indeks haritasının oluşturulması
    5.Örnek yorumların yazdırılması
    6.Transformer blok sınıfının tanımlanması
    7.Transformer tabanlı model sınıfının oluşturulması
    8.Modelin derlenmesi ve eğitilmesi
    9.Eğitim sonuçlarının grafiksel gösterilmesi
    10.Kullanıcıdan yorum alınıp modelin gerçek zamanlı tahmin yapması

Kurulumlar:
pip install numpy matplotlib tensorflow keras
"""
#1.gerekli kütüphanelerin içe aktarılması
import re  # DÜZELTME: noktalama işaretlerini temizlemek için
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
import keras  # DÜZELTME: keras.ops ile padding maskesi oluşturmak için
from tensorflow.keras import layers, models  # layerlarımız ve modellerimiz
from tensorflow.keras.datasets import imdb  # IMDB veri seti
from tensorflow.keras.preprocessing.sequence import pad_sequences

# DÜZELTME: her çalıştırmada aynı sonucu almak için sabit tohum (seed)
tf.keras.utils.set_random_seed(42)


#2. imdb veri setinin sayısal formatta içe alınması
max_features = 10000  # en çok kullanılan 10000 kelimeyi kullan
maxlen = 100  # her yorumun uzunluğu 100 kelime olacak şekilde ayarlanacak

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_features)

#3.padding uygulayarak dizilerin uzunluklarını eşitle
X_train = pad_sequences(X_train, maxlen=maxlen)  # eğitim verisini max uzunluğa göre ayarla
X_test = pad_sequences(X_test, maxlen=maxlen)  # test verisini max uzunluğa göre ayarla


#4.sayısal dizilerin tekrar metne çevrilmesi için kelime indeks haritasının oluşturulması
word_index = imdb.get_word_index()  # imdb deki kelimelerin indekslerini alır.

# kelime dizisini geri çevirmek için ters çevirme yapalım.
# +3 eklememizin sebebi özel karakterler için ayrılan indekslerdir (0,1,2,3).
reverse_word_index = {index + 3: word for word, index in word_index.items()}
reverse_word_index[0] = "<PAD>"     # padding için
reverse_word_index[1] = "<START>"   # başlangıç için
reverse_word_index[2] = "<UNK>"     # bilinmeyen kelime için
reverse_word_index[3] = "<UNUSED>"  # kullanılmayan


#5.örnek metinleri yazdıralım
def decode_review(encoded_review):
    return " ".join([reverse_word_index.get(i, "?") for i in encoded_review])

random_indices = np.random.choice(len(X_train), size=3, replace=False)  # rastgele 3 adet indeks seçer
for i in random_indices:
    print(f"Yorum: {decode_review(X_train[i])}")
    print(f"Etiket: {y_train[i]}")
    print()


#6.transformer block sınıfının tanımlanması
class TransformerBlock(layers.Layer):
    def __init__(self, embed_size, heads, dropout_rate=0.3):
        super(TransformerBlock, self).__init__()

        # dikkat mekanizması
        # num_heads = kafa sayısı, key_dim = her kafanın vektör boyutu
        self.attention = layers.MultiHeadAttention(num_heads=heads, key_dim=embed_size)

        # normalizasyon katmanları
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)

        # ileri besleme katmanı
        self.feed_forward = models.Sequential(
            [
                layers.Dense(embed_size * 4, activation="relu"),  # gizli katman boyutu embed_size*4
                layers.Dense(embed_size)  # çıkış boyutu embed_size
            ]
        )

        # dropout katmanları
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, x, training=False, attention_mask=None):
        # DÜZELTME: attention_mask ile <PAD> pozisyonlarına dikkat edilmez
        attention = self.attention(x, x, attention_mask=attention_mask)  # dikkat mekanizması
        x = self.norm1(x + self.dropout1(attention, training=training))  # residual connection ve normalizasyon
        feed_forward = self.feed_forward(x)  # ileri besleme katmanı
        return self.norm2(x + self.dropout2(feed_forward, training=training))  # residual connection ve normalizasyon


#7. transformer modelini oluştur.
class TransformerModel(models.Model):
    def __init__(self, num_layers, embed_size, heads, input_dim, output_dim, dropout_rate=0.3):
        super(TransformerModel, self).__init__()

        self.embedding = layers.Embedding(input_dim=input_dim, output_dim=embed_size)  # embedding katmanı
        self.transformer_blocks = [TransformerBlock(embed_size, heads, dropout_rate) for _ in range(num_layers)]
        self.global_avg_pooling = layers.GlobalAveragePooling1D()  # her özelliğin ortalamasını alıp tek vektör yapar
        self.dropout = layers.Dropout(dropout_rate)  # overfittingi önlemek için
        self.fc = layers.Dense(output_dim, activation="sigmoid")  # çıkış katmanı (2 sınıf -> sigmoid)

    def call(self, x, training=False):
        # DÜZELTME: padding maskesi. 0 (<PAD>) olmayan yerler True olur.
        mask = keras.ops.not_equal(x, 0)                   # (batch, maxlen)
        attention_mask = keras.ops.expand_dims(mask, axis=1)  # (batch, 1, maxlen)

        x = self.embedding(x)
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, training=training, attention_mask=attention_mask)
        # DÜZELTME: ortalama sadece gerçek kelimeler üzerinden alınır, <PAD>'ler dahil edilmez
        x = self.global_avg_pooling(x, mask=mask)
        x = self.dropout(x, training=training)
        return self.fc(x)


#8.modelin eğitilmesi
# hyperparameter tanımla
num_layers = 2        # DÜZELTME: 4 -> 2 (daha kararlı eğitim)
embed_size = 64       # embedding boyutu
num_heads = 4         # multi head yani kafa sayısı
input_dim = max_features
output_dim = 1        # 2 sınıflı sınıflandırma (sigmoid ile tek çıkış)
dropout_rate = 0.1    # dropout oranı

model = TransformerModel(num_layers, embed_size, num_heads, input_dim, output_dim, dropout_rate)
model.build(input_shape=(None, maxlen))

# DÜZELTME: daha küçük öğrenme oranı (varsayılan 0.001 -> 0.0001), model 0.5'e takılmasın
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train, y_train,
    epochs=4,         # DÜZELTME: 2 -> 4 (küçük öğrenme oranı daha çok epoch ister)
    batch_size=256,
    validation_data=(X_test, y_test)
)

# DÜZELTME: model öğrenmediyse uyar
son_val_acc = history.history["val_accuracy"][-1]
if son_val_acc < 0.75:
    print(f"\nUYARI: val_accuracy = {son_val_acc:.3f}. Model iyi öğrenmemiş, tahminler güvenilir olmayabilir. Kodu tekrar çalıştırın.\n")


#9.eğitim sonuçlarının grafiksel gösterilmesi
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()


#10.kullanıcıdan yorum alıp modelin gerçek zamanlı tahmin yapması
# DÜZELTME: metni eğitim verisiyle AYNI formata çeviriyoruz
#   - başa <START> (1) eklenir
#   - her kelimenin indeksine +3 eklenir
#   - sözlükte olmayan / ilk 10000'de olmayan kelimeler <UNK> (2) olur
#   - noktalama işaretleri temizlenir ("movie," -> "movie")
def predict_sentiment(model, text, word_index, maxlen, max_features=10000):
    words = re.findall(r"[a-z0-9']+", text.lower())

    encoded_text = [1]  # <START>
    for w in words:
        idx = word_index.get(w)
        if idx is not None and idx + 3 < max_features:
            encoded_text.append(idx + 3)
        else:
            encoded_text.append(2)  # <UNK>

    # print("Modelin gördüğü:", [reverse_word_index.get(i, "?") for i in encoded_text])

    padded_text = pad_sequences([encoded_text], maxlen=maxlen)
    prediction = model.predict(padded_text, verbose=0)
    return float(prediction[0][0])


# kullanıcıdan bir metin al (İngilizce olmalı)
user_input = input("Bir film yorumu girin (İngilizce): ")

sentiment_score = predict_sentiment(model, user_input, word_index, maxlen, max_features)

if sentiment_score > 0.5:
    sonuc = "olumlu"
else:
    sonuc = "olumsuz"

print(f"Tahmin sonucu {sonuc} -> skor: {sentiment_score:.4f}")




