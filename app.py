import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
import os

# ================= НАСТРОЙКИ =================
MODEL_DIR = "saved_models"
ENCODER_PATH = os.path.join(MODEL_DIR, "encoder.keras")
MLB_PATH = os.path.join(MODEL_DIR, "mlb.pkl")
KMEANS_PATH = os.path.join(MODEL_DIR, "kmeans.pkl")
NN_PATH = os.path.join(MODEL_DIR, "nn_model.pkl")
EMBEDDINGS_PATH = os.path.join(MODEL_DIR, "embeddings.npy")
DF_PATH = os.path.join(MODEL_DIR, "df_clean.pkl")
# =============================================

st.set_page_config(
    page_title="Perfume Clustering System",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌸 Нейросетевая система поиска аналогов парфюмов")
st.markdown("---")

@st.cache_resource
def load_models():
    """Загрузка всех необходимых моделей и данных."""
    try:
        encoder = keras.models.load_model(ENCODER_PATH)
        mlb = joblib.load(MLB_PATH)
        kmeans = joblib.load(KMEANS_PATH)
        nn_model = joblib.load(NN_PATH)
        embeddings = np.load(EMBEDDINGS_PATH)
        df = pd.read_pickle(DF_PATH)
        return encoder, mlb, kmeans, nn_model, embeddings, df
    except FileNotFoundError as e:
        st.error(f"❌ Файл не найден: {e}")
        st.info("Сначала запустите `python train_model.py` для обучения моделей.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Ошибка загрузки: {e}")
        st.stop()

# Загрузка моделей
with st.spinner("Загрузка моделей..."):
    encoder, mlb, kmeans, nn_model, embeddings, df = load_models()

# ================= БОКОВАЯ ПАНЕЛЬ =================
with st.sidebar:
    st.header("📊 Статистика")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Парфюмов", len(df))
    with col2:
        st.metric("Кластеров", len(df['cluster'].unique()))
    
    st.metric("Уникальных нот", len(mlb.classes_))
    
    st.divider()
    st.header("⚙️ Управление")
    
    if st.button("🔄 Переобучить модель", use_container_width=True):
        st.code("python train_model.py", language="bash")
        st.info("Запустите эту команду в терминале для переобучения.")
    
    st.divider()
    st.caption("Курсовая работа • Нейросетевые технологии")
    st.caption(f"Размерность эмбеддингов: {embeddings.shape[1]}")

# ================= ГЛАВНАЯ СТРАНИЦА =================
tab1, tab2, tab3 = st.tabs(["🔎 Поиск аналогов", "🌐 Визуализация", "📋 База данных"])

# --- Вкладка 1: Поиск аналогов ---
with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Выберите парфюм")
        
        # Сортируем по названию для удобства
        df_sorted = df.sort_values('name')
        full_names = (df_sorted['name'] + " — " + df_sorted['brand']).tolist()
        
        selected_name = st.selectbox(
            "Поиск по названию:",
            options=full_names,
            index=0,
            key="perfume_search"
        )
        
        if selected_name:
            idx = df_sorted.index[full_names.index(selected_name)]
            
            # Информация о выбранном парфюме
            st.markdown("### Выбранный парфюм")
            st.markdown(f"**🏷️ Название:** {df.iloc[idx]['name']}")
            st.markdown(f"**🏢 Бренд:** {df.iloc[idx]['brand']}")
            st.markdown(f"**📦 Кластер:** {df.iloc[idx]['cluster']}")
            
            with st.expander("📝 Все ноты"):
                notes = df.iloc[idx]['parsed_notes']
                st.write(", ".join(sorted(notes)))
            
            k_neighbors = st.slider(
                "Количество аналогов для поиска:",
                min_value=3,
                max_value=20,
                value=10,
                step=1
            )
            
            find_button = st.button(
                "🔍 Найти аналоги",
                type="primary",
                use_container_width=True
            )
    
    with col2:
        st.subheader("Результаты поиска аналогов")
        
        if find_button:
            with st.spinner("🔍 Поиск похожих ароматов..."):
                # Получаем эмбеддинг выбранного парфюма
                query_embedding = embeddings[idx].reshape(1, -1)
                
                # Ищем ближайших соседей
                distances, indices = nn_model.kneighbors(
                    query_embedding, 
                    n_neighbors=k_neighbors + 1
                )
                
                # Пропускаем первый результат (сам запрос)
                similar_indices = indices[0][1:]
                similarity_scores = 1 - distances[0][1:]
                
                # Формируем результаты
                results = []
                for i, sim_idx in enumerate(similar_indices):
                    row = df.iloc[sim_idx]
                    query_notes = set(df.iloc[idx]['parsed_notes'])
                    target_notes = set(row['parsed_notes'])
                    common_notes = query_notes.intersection(target_notes)
                    
                    results.append({
                        "№": i + 1,
                        "Название": row['name'],
                        "Бренд": row['brand'],
                        "Схожесть": similarity_scores[i],
                        "Общие ноты": ", ".join(sorted(list(common_notes))[:7]) if common_notes else "—",
                        "Кластер": row['cluster'],
                        "Всего нот": len(row['parsed_notes'])
                    })
                
                # Отображаем результаты
                if results:
                    # Заголовок с информацией
                    avg_similarity = np.mean([r['Схожесть'] for r in results])
                    st.markdown(f"**Найдено аналогов:** {len(results)} | **Средняя схожесть:** {avg_similarity:.1%}")
                    st.markdown("---")
                    
                    # Карточки с результатами
                    for i, res in enumerate(results):
                        with st.container():
                            cols = st.columns([3, 1, 2])
                            with cols[0]:
                                st.markdown(f"### {res['№']}. {res['Название']}")
                                st.markdown(f"*{res['Бренд']}*")
                            with cols[1]:
                                st.markdown(f"**Кластер {res['Кластер']}**")
                                st.markdown(f"Нот: {res['Всего нот']}")
                            with cols[2]:
                                # Индикатор схожести
                                score = res['Схожесть']
                                color = "🟢" if score > 0.8 else "🟡" if score > 0.6 else "🟠"
                                st.markdown(f"### {color} {score:.1%}")
                            
                            with st.expander(f"📝 Общие ноты ({len(res['Общие ноты'].split(',')) if res['Общие ноты'] != '—' else 0})"):
                                if res['Общие ноты'] != '—':
                                    for note in res['Общие ноты'].split(', '):
                                        st.markdown(f"- {note}")
                                else:
                                    st.write("Нет общих нот (схожесть на основе скрытых признаков)")
                            
                            st.markdown("---")
                else:
                    st.warning("Аналоги не найдены.")

# --- Вкладка 2: Визуализация ---
with tab2:
    st.subheader("🌐 Визуализация пространства ароматов")
    
    col1, col2, col3 = st.columns([2, 2, 3])
    
    with col1:
        viz_method = st.radio(
            "Метод снижения размерности:",
            ["t-SNE", "PCA"],
            horizontal=True,
            key="viz_method"
        )
    
    with col2:
        sample_size = st.slider(
            "Размер выборки:",
            min_value=500,
            max_value=min(5000, len(df)),
            value=min(2000, len(df)),
            step=500,
            key="sample_size"
        )
    
    with col3:
        color_by = st.radio(
            "Раскрасить по:",
            ["Кластер", "Бренд (топ-20)"],
            horizontal=True,
            key="color_by"
        )
    
    if st.button("🔄 Построить визуализацию", use_container_width=True, type="primary"):
        with st.spinner(f"Строим {viz_method} визуализацию..."):
            # Выборка данных
            df_sample = df.sample(n=sample_size, random_state=42)
            emb_sample = embeddings[df_sample.index]
            
            # Снижение размерности
            if viz_method == "t-SNE":
                reducer = TSNE(
                    n_components=2,
                    random_state=42,
                    perplexity=min(30, sample_size/3),
                    n_iter=1000
                )
            else:
                reducer = PCA(n_components=2, random_state=42)
            
            coords = reducer.fit_transform(emb_sample)
            
            # Подготовка данных для графика
            df_plot = pd.DataFrame({
                'x': coords[:, 0],
                'y': coords[:, 1],
                'Название': df_sample['name'].values,
                'Бренд': df_sample['brand'].values,
                'Кластер': df_sample['cluster'].values.astype(str),
                'Нот': df_sample['parsed_notes'].apply(len).values
            })
            
            # Выбираем цветовую схему
            if color_by == "Кластер":
                color_col = 'Кластер'
                title_color = "кластерам"
            else:
                # Топ-20 брендов
                top_brands = df['brand'].value_counts().head(20).index
                df_plot['Бренд (топ)'] = df_plot['Бренд'].apply(
                    lambda x: x if x in top_brands else 'Другие'
                )
                color_col = 'Бренд (топ)'
                title_color = "брендам"
            
            # Создаем график
            fig = px.scatter(
                df_plot,
                x='x',
                y='y',
                color=color_col,
                hover_data=['Название', 'Бренд', 'Нот'],
                title=f"Карта ароматов ({viz_method}, {len(df_plot)} точек, раскраска по {title_color})",
                opacity=0.7,
                size_max=8
            )
            
            fig.update_traces(marker=dict(size=6))
            fig.update_layout(
                height=700,
                xaxis_visible=False,
                yaxis_visible=False,
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=1.01
                )
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Пояснение
            st.info(
                "💡 **Интерпретация:** Каждая точка — парфюм. "
                "Близкие точки имеют похожий состав нот. "
                "Цвета показывают принадлежность к кластеру/бренду."
            )

# --- Вкладка 3: База данных ---
with tab3:
    st.subheader("📋 База данных парфюмов")
    
    # Статистика по кластерам
    with st.expander("📊 Статистика по кластерам", expanded=True):
        cluster_stats = df.groupby('cluster').agg(
            Количество=('name', 'count'),
            Среднее_нот=('parsed_notes', lambda x: np.mean([len(n) for n in x])),
            Популярные_бренды=('brand', lambda x: ', '.join(x.value_counts().head(3).index))
        ).round(1)
        
        st.dataframe(cluster_stats, use_container_width=True)
    
    # Поиск по базе
    st.markdown("### 🔍 Поиск по базе данных")
    
    col1, col2 = st.columns(2)
    with col1:
        search_query = st.text_input("Поиск по названию:", placeholder="Введите название...")
    with col2:
        cluster_filter = st.multiselect(
            "Фильтр по кластерам:",
            options=sorted(df['cluster'].unique()),
            default=[]
        )
    
    # Применяем фильтры
    df_filtered = df.copy()
    if search_query:
        df_filtered = df_filtered[
            df_filtered['name'].str.contains(search_query, case=False, na=False)
        ]
    if cluster_filter:
        df_filtered = df_filtered[df_filtered['cluster'].isin(cluster_filter)]
    
    st.markdown(f"**Найдено:** {len(df_filtered)} парфюмов")
    
    # Отображаем таблицу
    st.dataframe(
        df_filtered[['name', 'brand', 'cluster', 'parsed_notes']].assign(
            parsed_notes=lambda x: x['parsed_notes'].apply(lambda n: ', '.join(n[:10]) + ('...' if len(n) > 10 else ''))
        ).rename(columns={
            'name': 'Название',
            'brand': 'Бренд',
            'cluster': 'Кластер',
            'parsed_notes': 'Ноты (первые 10)'
        }),
        use_container_width=True,
        hide_index=True
    )

# ================= ПОДВАЛ =================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Курсовая работа: «Разработка нейросетевой системы для кластеризации парфюмов по схожести нот»<br>"
    "Фреймворк: TensorFlow/Keras • Интерфейс: Streamlit • Данные: Parfumo Database (Kaggle)"
    "</div>",
    unsafe_allow_html=True
)