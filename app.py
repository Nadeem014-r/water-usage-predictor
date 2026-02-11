import streamlit as st

#Streamlit is a Python framework that lets you turn your data science or machine-learning code into a web app in minutes, without needing HTML, CSS, or JavaScript.
#Think of it like this 👇
#Streamlit = “UI for ML made stupidly simple”

import pandas as pd
from sklearn.tree import DecisionTreeRegressor

# ======================================================
# PAGE CONFIGURATION
# ======================================================
st.set_page_config(
    page_title="Smart Water Tank Assistant",
    layout="centered"
)

# ======================================================
# CUSTOM CSS (UI BEAUTIFICATION)
# ======================================================
st.markdown("""
<style>
.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #1f4e79;
}
.subtitle {
    font-size: 18px;
    color: #555;
    margin-bottom: 10px;
}
.section-title {
    font-size: 22px;
    font-weight: bold;
    color: #2c7be5;
    margin-top: 20px;
}
.card {
    background-color: #f8f9fa;
    padding: 15px;
    border-radius: 10px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# HEADER
# ======================================================
st.markdown("<div class='main-title'>🚰 Smart Water Tank Assistant</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>AI-powered prediction & decision support for daily water usage</div>",
    unsafe_allow_html=True
)
st.markdown("---")

# ======================================================
# LOAD DATA & TRAIN MODEL
# ======================================================
@st.cache_data
def train_model():
    data = pd.read_csv("MLdata/household_water_consumption.csv")

    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date")

    # Feature engineering
    data["DayOfWeek"] = data["Date"].dt.dayofweek
    data["Prev_Day_Total"] = data["Total_Liters"].shift(1)

    data["Today_Total"] = (
        data["Bathroom_Liters"]
        + data["Kitchen_Liters"]
        + data["Laundry_Liters"]
        + data["Gardening_Liters"]
    )

    data["Next_Day_Total"] = data["Total_Liters"].shift(-1)
    data = data.dropna()

    X = data[
        [
            "Bathroom_Liters",
            "Kitchen_Liters",
            "Laundry_Liters",
            "Gardening_Liters",
            "Today_Total",
            "Prev_Day_Total",
            "DayOfWeek",
        ]
    ]

    y = data["Next_Day_Total"]

    model = DecisionTreeRegressor(max_depth=2, random_state=42)
    model.fit(X, y)

    return model, data


model, data = train_model()

# ======================================================
# USER INPUT SECTION
# ======================================================
st.markdown("<div class='section-title'>🧾 Enter Today’s Details</div>", unsafe_allow_html=True)
st.caption("ℹ️ Enter approximate values in liters")

tank_capacity = st.number_input(
    "🏷️ Tank Capacity (liters)", min_value=100, value=1000
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("🏠 Household Usage")
    bathroom = st.number_input("🚿 Bathroom", min_value=0, value=200)
    kitchen = st.number_input("🍳 Kitchen", min_value=0, value=100)

with col2:
    st.subheader("🧺 Other Usage")
    laundry = st.number_input("🧺 Laundry", min_value=0, value=80)
    gardening = st.number_input("🌱 Gardening", min_value=0, value=50)

st.subheader("👥 Tomorrow’s Special Condition")
guests = st.number_input(
    "Number of guests expected tomorrow", min_value=0, value=0
)

# ======================================================
# PREDICTION
# ======================================================
if st.button("🔮 Predict Water Usage"):

    latest_day = data.iloc[-1]

    today_total = bathroom + kitchen + laundry + gardening

    input_features = [[
        bathroom,
        kitchen,
        laundry,
        gardening,
        today_total,
        latest_day["Total_Liters"],
        latest_day["DayOfWeek"],
    ]]

    predicted_tomorrow = model.predict(input_features)[0]

    extra_water_per_guest = 50
    guest_water = guests * extra_water_per_guest
    final_prediction = predicted_tomorrow + guest_water

    # ==================================================
    # 🚨 HARD REALITY CHECK (NEW FIX)
    # ==================================================
    if today_total >= tank_capacity:

        st.markdown("<div class='section-title'>🚨 Critical Water Alert</div>", unsafe_allow_html=True)
        st.error(
            "❌ **Tank water has already finished today.**\n\n"
            "Today's usage has exceeded the tank capacity.\n"
            "**Immediate refill is required before any activity.**"
        )

        st.markdown("<div class='section-title'>🚿 Possible Activities</div>", unsafe_allow_html=True)

        st.markdown("""
- 🚿 **Showers:** 0  
- 🧺 **Laundry cycles:** 0  
- 🍳 **Cooking activities:** 0  
- 🌱 **Gardening sessions:** 0  
""")

        st.markdown("<div class='section-title'>⚠️ Usage Suggestions</div>", unsafe_allow_html=True)
        st.error("🚫 All water-based activities must be stopped until the tank is refilled.")

    else:
        days_left = tank_capacity / final_prediction
        hours_left = days_left * 24

        data_points = len(data)
        if data_points < 30:
            confidence = "Low"
        elif data_points < 90:
            confidence = "Medium"
        else:
            confidence = "High"

        st.markdown("<div class='section-title'>📊 Prediction Summary</div>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("💧 Tomorrow’s Usage", f"{round(final_prediction, 2)} L")
        col2.metric("📅 Days Left", f"{round(days_left, 2)}")
        col3.metric("⏱️ Hours Left", f"{round(hours_left, 1)}")

        if guests > 0:
            st.info(f"ℹ️ Extra **{guest_water} liters** added due to **{guests} guest(s)**.")

        st.markdown(f"**Prediction confidence:** `{confidence}`")

        remaining_water = tank_capacity - final_prediction

        showers_left = max(0, remaining_water // 40)
        laundry_left = max(0, remaining_water // 80)
        cooking_left = max(0, remaining_water // 10)
        gardening_left = max(0, remaining_water // 50)

        st.markdown("<div class='section-title'>🚿 Possible Activities</div>", unsafe_allow_html=True)

        st.markdown(f"""
- 🚿 **Showers:** {int(showers_left)}
- 🧺 **Laundry cycles:** {int(laundry_left)}
- 🍳 **Cooking activities:** {int(cooking_left)}
- 🌱 **Gardening sessions:** {int(gardening_left)}
""")

        st.markdown("<div class='section-title'>⚠️ Usage Suggestions</div>", unsafe_allow_html=True)

        if days_left <= 1:
            st.error("❌ Avoid showers, laundry, and gardening. Refill the tank immediately.")
            st.info("✅ Only essential cooking is recommended.")
        elif days_left <= 2:
            st.warning("⚠️ Avoid laundry and gardening. Limit showers.")
        else:
            st.success("✅ Water level is sufficient. All activities are safe.")

# ======================================================
# FOOTER
# ======================================================
st.markdown("---")
st.caption(
    "💡 Built with Machine Learning to promote smart and sustainable water usage."
)
