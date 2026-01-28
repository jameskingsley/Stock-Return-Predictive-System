## Stock Return Prediction System

##### End-to-End ML Inference & Monitoring Application

###  Project Overview

This project is a production-style stock return prediction system built using an ensemble machine learning model, served via FastAPI, and consumed through a Streamlit web interface.

###### It demonstrates:

 Feature-engineered ML modeling

  Real-time inference

  Request-level logging

Experiment & inference monitoring with ClearML

Clean UI for business users

###### Model Details

Model type: Ensemble (Random Forest + Gradient Boosting)

Task: Stock return regression

Input features: 8 engineered numerical features

Output: Predicted stock return (continuous value)

###### Input Features

The model expects the following features in this exact order:

adj_close

close

high

low

open

volume

SMA_20

SMA_50

 Feature order is critical and matches training.

###### System Architecture
Streamlit UI
     |
FastAPI Inference Service
     |
Ensemble ML Model
     |
ClearML (metrics & monitoring)
     |
Local Request Logs

###### Tech Stack
* Layer	Technology
* Frontend	Streamlit
* Backend API	FastAPI
* ML	Scikit-learn
* Monitoring	ClearML
* Logging	Python logging
* Serialization	Joblib
* Deployment	Local / Cloud-ready
  
#####  Monitoring & Logging
######  ClearML (Inference Monitoring)

Prediction values

Inference latency

Prediction direction (Up / Down)

Prediction distributions

 Request Logging

Each API request is logged with:

Input features

Prediction value

Latency

Example log entry:

features=[[81.2, 82.1, 83.0, 80.9, 81.5, 120345000, 80.4, 79.9]] | prediction=-0.07567 | latency=0.37s


###### Author

James Kingsley Philip
Data Scientist | ML Engineer
