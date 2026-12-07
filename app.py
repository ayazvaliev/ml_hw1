import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


@st.cache_resource
def load_artifact():
    with Path(__file__).with_name("HW1_model.pickle").open("rb") as file:
        return pickle.load(file)


labels = {
    "name": "Марка",
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "fuel": "Топливо",
    "seller_type": "Тип продавца",
    "transmission": "Коробка передач",
    "owner": "Предыдущие владельцы",
    "mileage": "Топливная экономичность, км/л или км/кг",
    "engine": "Объём двигателя, см³",
    "max_power": "Максимальная мощность, л.с.",
    "torque": "Максимальный крутящий момент, Н·м",
    "seats": "Число мест",
    "max_torque_rpm": "Обороты максимального момента, об/мин",
}
whole_number_columns = {"year", "km_driven", "engine", "max_torque_rpm"}

st.set_page_config(page_title="Цена автомобиля", layout="wide")
artifact = load_artifact()
st.title("Цена подержанного автомобиля")

prediction_tab, data_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])
with prediction_tab:
    with st.form("car_features"):
        form_columns = st.columns(2)
        features = {}
        for index, name in enumerate(artifact["columns"]):
            with form_columns[index % len(form_columns)]:
                if name in artifact["category_options"]:
                    features[name] = st.selectbox(labels[name], artifact["category_options"][name])
                elif name in whole_number_columns:
                    features[name] = st.number_input(
                        labels[name], min_value=0, value=round(artifact["number_defaults"][name])
                    )
                else:
                    features[name] = st.number_input(
                        labels[name], min_value=0.0, value=float(artifact["number_defaults"][name])
                    )
        submitted = st.form_submit_button("Оценить цену", type="primary")

    if submitted:
        observation = pd.DataFrame([features], columns=artifact["columns"])
        price = artifact["model"].predict(observation)[0]
        if price >= 0:
            st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))
        else:
            st.warning("Для этого набора признаков модель дала отрицательную цену.")

with data_tab:
    variable = st.selectbox("Распределение на тренировочных данных", list(artifact["histograms"]))
    counts = artifact["histograms"][variable]
    figure, axis = plt.subplots(figsize=(9, 3.2))
    axis.bar(counts.index, counts.values)
    axis.set_ylabel("Автомобили")
    axis.tick_params(axis="x", labelrotation=55, labelsize=8)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

with weights_tab:
    st.caption(artifact["model_name"])
    weights = artifact["coefficients"]
    largest = weights.loc[weights.abs().nlargest(12).index].iloc[::-1]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.barh(largest.index, largest.values, color=["#b34c37" if weight < 0 else "#285e8e" for weight in largest])
    axis.axvline(0, color="gray", linewidth=1)
    axis.set_xlabel("Коэффициент")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
