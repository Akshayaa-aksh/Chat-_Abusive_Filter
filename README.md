## Project Overview

The Chat Abusive Language Filter is a real-time content moderation system built using Machine Learning and rule-based filtering.

It detects and blocks abusive or offensive messages in a chat environment. The system combines:

TF-IDF + Logistic Regression (ML-based detection)

Rule-based banned keyword filtering

Masked word normalization (e.g., f*ck, f@ck)

Logging of blocked messages

Streamlit-based interactive UI

This project demonstrates practical NLP preprocessing, classification, and real-time moderation logic.

## Objective

To design and implement a chat moderation system capable of:

Detecting abusive language

Preventing offensive messages

Logging flagged content

Providing real-time feedback via a web interface

## System Architecture

The system follows a modular design:

Dataset Layer → Labeled chat messages (normal / abusive)

Preprocessing Layer → Text cleaning, stopword removal

ML Model Layer → TF-IDF + Logistic Regression

Rule-Based Layer → Keyword detection for explicit words

Moderation Engine → Combined decision logic

UI Layer → Streamlit web application

Logging System → Blocked messages stored in logs.txt

## How to Run the Project
1️⃣ Install Dependencies
pip install nltk pandas scikit-learn streamlit

2️⃣ Generate Dataset
python generate_dataset.py

3️⃣ Preprocess Data
python preprocessing.py

4️⃣ Train Model
python train_model.py

5️⃣ Run Streamlit App
streamlit run app.py