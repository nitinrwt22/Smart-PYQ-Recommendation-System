# Smart PYQ Recommendation and Answer Summarization System

An AI-powered NLP system designed to analyze previous year questions (PYQs), classify them by topic, recommend relevant questions for study, and provide concise answer summaries.

## Project Structure

This project is organized into several key directories:

- **`dataset/`**: Contains raw and processed CSV files of questions. This is the source of truth for the recommendation and classification engines.
- **`src/`**: The core source code of the project, including:
  - `preprocessing.py`: Tools for text cleaning, normalization, and tokenization.
  - `classification.py`: Logic for automated subject and topic classification.
  - `recommendation.py`: Algorithms to suggest relevant questions based on user input or progress.
  - `summarization.py`: NLP models for generating concise summaries of student answers or textbook solutions.
- **`models/`**: Stores trained machine learning models, transformer weights, and vectorizers for persistence.
- **`notebooks/`**: A workspace for data exploration, model training experiments, and prototyping in Jupyter.
- **`app.py`**: The Streamlit interface that provides a user-friendly dashboard for interacting with the system.
- **`requirements.txt`**: List of Python dependencies required to run the project.

## Getting Started

1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the application:
   ```bash
   streamlit run app.py
   ```
