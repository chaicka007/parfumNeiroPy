import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import os
import kagglehub

# ================= НАСТРОЙКИ =================
MODEL_DIR = "saved_models"
ENCODER_PATH = os.path.join(MODEL_DIR, "encoder.keras")
AUTOENCODER_PATH = os.path.join(MODEL_DIR, "autoencoder.keras")
MLB_PATH = os.path.join(MODEL_DIR, "mlb.pkl")
KMEANS_PATH = os.path.join(MODEL_DIR, "kmeans.pkl")
NN_PATH = os.path.join(MODEL_DIR, "nn_model.pkl")
EMBEDDINGS_PATH = os.path.join(MODEL_DIR, "embeddings.npy")
DF_PATH = os.path.join(MODEL_DIR, "df_clean.pkl")

ENCODING_DIM = 64      # Размерность скрытого представления
N_CLUSTERS = 15        # Число кластеров
EPOCHS = 50            # Эпох обучения
BATCH_SIZE = 64        # Размер батча
MIN_NOTE_FREQ = 10     # Минимальная частота ноты для включения в словарь
# =============================================

def download_dataset():
    """Загрузка датасета через kagglehub."""
    print("[0/6] Загрузка датасета с Kaggle...")
    path = kagglehub.dataset_download("ibrahimqasimi/parfumo-perfume-database-59k-fragrances")
    print(f"   Датасет загружен в: {path}")
    
    # Ищем CSV файл в загруженной папке
    csv_files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith('.csv'):
                csv_files.append(os.path.join(root, file))
    
    if not csv_files:
        raise FileNotFoundError("CSV файл не найден в загруженном датасете!")
    
    print(f"   Найден файл: {os.path.basename(csv_files[0])}")
    return csv_files[0]

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # 0. Загрузка датасета
    dataset_path = download_dataset()
    
    # 1. Загрузка и очистка данных
    print("[1/6] Загрузка и анализ данных...")
    df = pd.read_csv(dataset_path)
    
    # Смотрим структуру датасета
    print(f"\n   Размер датасета: {df.shape}")
    print(f"   Колонки: {list(df.columns)}")
    print(f"\n   Первые 3 строки:")
    print(df.head(3).to_string())
    
    # Ищем колонку с нотами (может называться по-разному)
    notes_column = None
    for col in df.columns:
        if 'note' in col.lower() or 'accord' in col.lower() or 'scent' in col.lower():
            notes_column = col
            break
    
    if notes_column is None:
        # Если не нашли по названию, просим пользователя указать
        print("\n   Доступные колонки:")
        for i, col in enumerate(df.columns):
            print(f"   [{i}] {col} - тип: {df[col].dtype}, пример: {df[col].iloc[0]}")
        
        print("\n   Не удалось автоматически найти колонку с нотами.")
        col_idx = int(input("   Введите номер колонки с нотами: "))
        notes_column = df.columns[col_idx]
    
    print(f"\n   Используем колонку для нот: '{notes_column}'")
    
    # Очистка данных
    df_clean = df.copy()
    
    # Находим колонки с названием и брендом
    name_col = None
    brand_col = None
    for col in df.columns:
        col_lower = col.lower()
        if 'name' in col_lower or 'title' in col_lower or 'perfume' in col_lower:
            if name_col is None:
                name_col = col
        if 'brand' in col_lower or 'house' in col_lower or 'designer' in col_lower or 'company' in col_lower:
            if brand_col is None:
                brand_col = col
    
    if name_col is None:
        name_col = df.columns[0]  # Берем первую колонку как название
    if brand_col is None:
        brand_col = df.columns[1]  # Берем вторую колонку как бренд
    
    print(f"   Колонка названия: '{name_col}'")
    print(f"   Колонка бренда: '{brand_col}'")
    
    # Создаем чистый DataFrame
    df_clean = df[[name_col, brand_col, notes_column]].dropna(subset=[notes_column]).copy()
    df_clean.columns = ['name', 'brand', 'notes_raw']
    
    # Парсим ноты
    print("\n[2/6] Парсинг и векторизация нот...")
    
    # Пробуем разные разделители
    def parse_notes(notes_str):
        if pd.isna(notes_str):
            return []
        
        # Приводим к строке
        notes_str = str(notes_str).strip()
        
        # Пробуем разделить по разным символам
        for sep in [',', ';', '\n', '·', '•', '*', '-', '/', '|']:
            if sep in notes_str:
                parts = notes_str.split(sep)
                # Если получилось больше 1 части, используем этот разделитель
                if len(parts) > 1:
                    break
        else:
            parts = [notes_str]
        
        # Очищаем каждую ноту
        notes = []
        for note in parts:
            note = note.strip().lower()
            # Убираем лишние пробелы и символы
            note = ' '.join(note.split())
            if len(note) > 1 and note not in ['', ' ', 'n/a', 'nan', 'none', 'no notes']:
                notes.append(note)
        
        return list(set(notes))  # Убираем дубликаты
    
    df_clean['parsed_notes'] = df_clean['notes_raw'].apply(parse_notes)
    
    # Убираем парфюмы с пустым списком нот
    df_clean = df_clean[df_clean['parsed_notes'].apply(len) > 0].reset_index(drop=True)
    print(f"   После очистки осталось {len(df_clean)} парфюмов")
    print(f"   Пример нот: {df_clean['parsed_notes'].iloc[0]}")
    
    # Фильтруем редкие ноты
    all_notes = [note for sublist in df_clean['parsed_notes'] for note in sublist]
    note_counts = pd.Series(all_notes).value_counts()
    common_notes = note_counts[note_counts >= MIN_NOTE_FREQ].index.tolist()
    
    print(f"   Всего уникальных нот: {len(note_counts)}")
    print(f"   Частых нот (встречаются ≥{MIN_NOTE_FREQ} раз): {len(common_notes)}")
    
    df_clean['filtered_notes'] = df_clean['parsed_notes'].apply(
        lambda lst: [n for n in lst if n in common_notes]
    )
    df_clean = df_clean[df_clean['filtered_notes'].apply(len) > 0].reset_index(drop=True)
    
    # Векторизация
    mlb = MultiLabelBinarizer()
    X = mlb.fit_transform(df_clean['filtered_notes'])
    print(f"   Размерность one-hot векторов: {X.shape}")
    
    joblib.dump(mlb, MLB_PATH)
    df_clean.to_pickle(DF_PATH)
    
    # 3. Обучение автоэнкодера
    print("\n[3/6] Построение и обучение автоэнкодера...")
    input_dim = X.shape[1]
    
    # Энкодер
    input_layer = keras.Input(shape=(input_dim,))
    x = layers.Dense(512, activation='relu')(input_layer)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation='relu')(x)
    encoded = layers.Dense(ENCODING_DIM, activation='relu', name='bottleneck')(x)
    
    # Декодер
    x = layers.Dense(128, activation='relu')(encoded)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    decoded = layers.Dense(input_dim, activation='sigmoid')(x)
    
    autoencoder = keras.Model(input_layer, decoded, name="autoencoder")
    encoder = keras.Model(input_layer, encoded, name="encoder")
    
    autoencoder.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), 
                        loss='binary_crossentropy')
    
    autoencoder.summary()
    
    X_train, X_val = train_test_split(X, test_size=0.1, random_state=42)
    
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )
    
    print("   Начинаем обучение...")
    history = autoencoder.fit(
        X_train, X_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        validation_data=(X_val, X_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    print(f"   Обучение завершено. Финальный val_loss: {history.history['val_loss'][-1]:.4f}")
    
    encoder.save(ENCODER_PATH)
    autoencoder.save(AUTOENCODER_PATH)
    
    # 4. Получение эмбеддингов
    print("\n[4/6] Получение эмбеддингов...")
    embeddings = encoder.predict(X, verbose=0)
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"   Форма эмбеддингов: {embeddings.shape}")
    
    # 5. Кластеризация
    print("\n[5/6] Кластеризация...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init='auto')
    clusters = kmeans.fit_predict(embeddings)
    joblib.dump(kmeans, KMEANS_PATH)
    
    # Распределение по кластерам
    cluster_counts = pd.Series(clusters).value_counts().sort_index()
    print("   Распределение по кластерам:")
    for cluster, count in cluster_counts.items():
        print(f"      Кластер {cluster}: {count} парфюмов ({count/len(clusters)*100:.1f}%)")
    
    # 6. Модель поиска ближайших соседей
    print("\n[6/6] Построение модели поиска соседей...")
    nn_model = NearestNeighbors(n_neighbors=11, metric='cosine')
    nn_model.fit(embeddings)
    joblib.dump(nn_model, NN_PATH)
    
    # Добавляем кластеры в DataFrame
    df_clean['cluster'] = clusters
    df_clean.to_pickle(DF_PATH)
    
    print("\n" + "="*50)
    print("✓ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print(f"  Парфюмов в базе: {len(df_clean)}")
    print(f"  Уникальных нот: {input_dim}")
    print(f"  Кластеров: {N_CLUSTERS}")
    print(f"  Модели сохранены в: {MODEL_DIR}/")
    print("="*50)

if __name__ == "__main__":
    main()