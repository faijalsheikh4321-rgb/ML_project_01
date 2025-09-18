import streamlit as st 
import pandas as pd 
import requests 


st.title("Tip Prediction App")

st.write("please enter the details to get tip amount")

# input data 
total_bill = st.number_input("Total_bill",min_value = 0) #25
sex = st.selectbox("sex",options = ["Male","Female"])
smoker = st.selectbox("smoker",options = ["Yes","No"])
day = st.selectbox("day",options = ["Thur","Fri","Sat","Sun"])
time = st.selectbox("time",options = ["Lunch","Dinner"])
size = st.number_input("size",min_value = 10)


if st.button("predict"):
    input_data = {"total_bill":total_bill,
                  "sex":sex,
                  "smoker":smoker,
                  "day":day,
                  "time":time,
                  "size":size} 
    response = requests.post("http://127.0.0.1:5000/predict",json=input_data)
    if response.status_code ==200:
        prediction = response.json().get("prediction")
        st.write("The tip value is ",prediction)
    else:
        st.write("error in prediction ")
        