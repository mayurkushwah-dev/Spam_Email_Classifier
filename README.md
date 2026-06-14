# Spam Email Classifier Using Machine Learning

## Project Overview
This project classifies messages as spam or not spam using Machine Learning and Natural Language Processing techniques. It uses text data to train a model that can predict whether a given message is spam.

## Objective
To build a machine learning model that can accurately detect spam messages from normal messages.

## Technologies Used
Python  
Pandas  
Scikit-learn  
Matplotlib  
Seaborn  

## Dataset
The dataset contains labeled SMS messages with two columns:
- v1: Label (spam or ham)
- v2: Message text

## Machine Learning Algorithm
Multinomial Naive Bayes

## Project Workflow
Load Dataset  
Data Cleaning and Preprocessing  
Label Encoding  
Text Vectorization using CountVectorizer  
Train-Test Split  
Model Training  
Model Evaluation  
Prediction System  

## Results
Accuracy: 0.9838 (approximately 98%)  

The model shows high accuracy in distinguishing between spam and non-spam messages.

## Features
Classifies messages as spam or not spam  
Displays accuracy score  
Shows confusion matrix  
Provides real-time message prediction  

## How to Run
Install required libraries:

pip install pandas scikit-learn matplotlib seaborn

Run the program:

python spam_classifier.py