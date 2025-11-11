# Telco Customer Churn Prediction Model

This repository contains a complete machine learning project focused on predicting customer churn for a telecommunications company.

## Project Overview

The primary goal of this project is to build a model that can accurately predict whether a customer will "churn" (leave the company) or not. By identifying at-risk customers, a business can proactively offer them incentives and retention campaigns, which is significantly more cost-effective than acquiring new customers.

This project demonstrates an end-to-end data science workflow, from data cleaning and pre-processing to model training and, most importantly, translating technical results into a clear, non-technical summary for business stakeholders.

## The Final Result

The machine learning model (a Logistic Regression) achieved a solid **78.75% accuracy** on the unseen test data.

This means the model can correctly identify whether a customer will stay or leave approximately 79 out of 100 times.

### Non-Technical Summary for Stakeholders

> "Our new customer churn model is a strong first step, correctly identifying the difference between a 'loyal' and 'at-risk' customer about 79% of the time. In simple terms, for every 100 customers we analyze, the model will accurately predict whether they are going to leave or stay for roughly 79 of them. This provides a solid, reliable foundation for us to start identifying at-risk customers and targeting them with retention campaigns *before* they decide to leave."

## Skills Demonstrated

This project showcases a "synergy" of technical and analytical skills:

* **Python:** The core language used for the project.
* **Pandas:** Used for loading, cleaning, and pre-processing the raw data.
* **Scikit-learn:** Used for data scaling, splitting the data, and building the `LogisticRegression` model.
* **Machine Learning:** Supervised learning (classification), model evaluation, and best practices.
* **Prompt Engineering:** Using generative AI as an expert partner to analyze technical results and generate the non-technical summary for business stakeholders.

## How to Use

To see the complete, step-by-step process, you can view the Jupyter Notebook:

* **`Telco_Customer_Churn_Prediction.ipynb`**

The notebook is fully documented with markdown text explaining each step, from loading the data (Step 1) to the final model evaluation (Step 4) and the non-technical conclusion (Step 5).
