import streamlit as st

st.set_page_config(
    page_title="Smart PYQ Recommendation System",
    page_icon="📚",
    layout="wide"
)

st.title("Smart PYQ Recommendation & Answer Summarization System")
st.markdown("""
Welcome to the Smart PYQ Recommendation System. This dashboard will help you:
- **Recommend** relevant previous year questions.
- **Classify** questions by subject and topic.
- **Summarize** complex answers into concise points.
""")

st.sidebar.title("Navigation")
selection = st.sidebar.radio("Go to", ["Home", "Recommendation", "Summarization", "Analytics"])

if selection == "Home":
    st.info("Upload your training dataset in the 'dataset' folder to get started.")
else:
    st.warning(f"The {selection} module is under development.")
