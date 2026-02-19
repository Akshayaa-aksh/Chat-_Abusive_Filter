import streamlit as st
import pickle
from moderation import moderate_message

# Load metrics
metrics = pickle.load(open("metrics.pkl", "rb"))

st.set_page_config(page_title="AI Chat Moderation System", layout="centered")

st.title("🚨 AI Chat Abusive Language Filter")
st.markdown("### Real-Time NLP Based Content Moderation System")

# ------------------------------
# Model Performance Section
# ------------------------------
st.markdown("---")
st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)
col1.metric("Training Accuracy", f"{metrics['train_accuracy']:.2f}")
col2.metric("Validation Accuracy", f"{metrics['validation_accuracy']:.2f}")
col3.metric("Test Accuracy", f"{metrics['test_accuracy']:.2f}")

st.markdown("---")

# ------------------------------
# Message Analyzer Section
# ------------------------------
st.subheader("💬 Message Analyzer")

user_input = st.text_area("Enter your message:", height=120)

if st.button("Analyze Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        status, confidence, prob_abusive, prob_normal = moderate_message(user_input)

        if status == "blocked":
            st.error("🚫 Message Blocked")
        else:
            st.success("✅ Message Allowed")

        st.markdown("### 🔍 Prediction Details")
        st.write(f"Confidence Score: {confidence:.2f}")
        st.write(f"Probability (Abusive): {prob_abusive:.2f}")
        st.write(f"Probability (Normal): {prob_normal:.2f}")

