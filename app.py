import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Student Performance Predictor")

st.title("📊 Student Performance Prediction System")

st.write("Enter student details to predict performance")

# Inputs
studytime = st.slider("Study Time (1–4)", 1, 4)
absences = st.number_input("Absences", 0, 100)
g1 = st.number_input("G1 Marks (0–30)", 0, 30)
g2 = st.number_input("G2 Marks (0–30)", 0, 30)

# Convert marks (30 → 20 scale)
g1 = (g1 / 30) * 20
g2 = (g2 / 30) * 20

if st.button("Predict"):

    input_data = np.array([[studytime, absences, g1, g2]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    confidence = max(probability) * 100

    # Risk Logic
    risk = "High Risk ⚠️" if absences > 10 else "Low Risk ✅"

    # Category Logic
    avg_marks = (g1 + g2) / 2
    if avg_marks < 10:
        category = "Weak Student 📉"
    elif avg_marks < 15:
        category = "Average Student 📊"
    else:
        category = "Excellent Student 🚀"

    # Result
    st.subheader("📌 Result")
    if prediction == 1:
        st.success("Pass ✅")
    else:
        st.error("Fail ❌")

    st.write(f"Confidence: {confidence:.2f}%")
    st.write(f"Risk Level: {risk}")
    st.write(f"Category: {category}")

    # Study Plan
    st.subheader("📚 Suggested Study Plan")

    if prediction == 0:
        st.write("- Study at least 3–4 hours daily")
        st.write("- Focus on weak subjects")
        st.write("- Reduce distractions")
    else:
        st.write("- Maintain consistency")
        st.write("- Practice advanced problems")

    import matplotlib.pyplot as plt
    
    st.subheader("📊 Performance Visualization")
    
    # Data for graph
    labels = ['G1', 'G2']
    values = [g1, g2]
    
    fig, ax = plt.subplots()
    ax.bar(labels, values)
    
    ax.set_ylabel("Marks (out of 20)")
    ax.set_title("Student Marks Comparison")
    
    st.pyplot(fig)
