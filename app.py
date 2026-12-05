
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")

st.title("🚗 Прогноз стоимости автомобиля")
st.write("Загрузите CSV-файл с характеристиками автомобилей.")

# Загружаем модель
with open("best_model.pickle", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
ohe = bundle["ohe"]
medians = bundle["medians"]
feature_columns = bundle["feature_columns"]

# Категориальные признаки из ноутбука
cat_cols = [
    'name', 'fuel', 'seller_type',
    'transmission', 'owner', 'seats'
]


# Обработка torque
def split_torque(x):
    s = str(x).lower().replace(',', '')
    n = re.findall(r'\d+(?:\.\d+)?', s)

    if not n:
        return pd.Series([np.nan, np.nan])

    torque = float(n[0])

    if 'kgm' in s:
        torque *= 9.80665

    return pd.Series([torque, float(n[-1])])


# Предобработка
def preprocess(data):
    data = data.copy()

    data = data.drop(
        columns=["selling_price"],
        errors="ignore"
    )

    # Проверяем наличие нужных столбцов
    required = [
        'name', 'fuel', 'seller_type', 'transmission',
        'owner', 'seats', 'year', 'km_driven',
        'mileage', 'engine', 'max_power', 'torque'
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(f"Отсутствуют столбцы: {missing}")

    # Числовые признаки
    for col in ['mileage', 'engine', 'max_power']:
        data[col] = pd.to_numeric(
            data[col].astype(str).str.extract(
                r'(\d+(?:\.\d+)?)'
            )[0],
            errors='coerce'
        )

    for col in ['year', 'km_driven', 'seats']:
        data[col] = pd.to_numeric(
            data[col], errors='coerce'
        )

    # Разделяем torque
    data[['torque', 'max_torque_rpm']] = (
        data['torque'].apply(split_torque)
    )

    # Обрабатываем name так же, как при обучении
    data['name'] = (
        data['name'].astype(str)
        .str.split().str[0].str.lower()
    )

    # Заполняем пропуски медианами train
    data = data.fillna(medians)

    data[['engine', 'seats']] = (
        data[['engine', 'seats']].astype(int)
    )

    # OneHotEncoding
    encoded = pd.DataFrame(
        ohe.transform(data[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=data.index
    )

    data = pd.concat(
        [data.drop(columns=cat_cols), encoded],
        axis=1
    )

    # Сохраняем исходный порядок признаков
    data = data.reindex(columns=feature_columns)

    if data.isna().any().any():
        raise ValueError("После обработки остались пропуски.")

    return data


# Загрузка файла
uploaded_file = st.file_uploader(
    "Загрузить CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Исходные данные")
        st.dataframe(df.head())

        X = preprocess(df)

        # Предсказание
        predictions = model.predict(X)

        result = df.copy()
        result["predicted_price"] = predictions.round(2)

        st.subheader("Результаты")
        st.dataframe(result)

        st.metric(
            "Средняя прогнозируемая стоимость",
            f"{predictions.mean():,.0f}"
        )

        st.download_button(
            "Скачать результаты",
            result.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "predictions.csv",
            "text/csv"
        )

        st.success("Предсказания успешно выполнены!")

    except Exception as e:
        st.error(f"Ошибка: {e}")
