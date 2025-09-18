from flask  import Flask,request,jsonify
# Flask is to create the api end point
# request is to get the data from the user
# jsonify is to send the data in json format
import pandas as pd
import joblib # for loading the model

app = Flask(__name__)  # creating an object of flask class 

# load the trained data 
model=joblib.load("random_forest_nodel.pkl") # loading the model 

@app.route("/predict", methods =["POST"])
def predict():
   """API endpoint to get prediction  trained model ."""
   data = request.json # get data from the request {"total_bill":16.99,"sex":"male"....}
   input_df=pd.DataFrame([{"total_bill":data["total_bill"],
                         "sex":data["sex"],
                         "smoker":data["smoker"],
                         "day":data["day"],
                         "time":data["time"],
                         "size":data["size"]}]) # convert  data into dataframe
    #convert  data into dataframe
   prediction=model.predict(input_df) # make prediction # array [tip_value]
   return jsonify({"prediction":prediction[0]}) # return prediction as json 


if __name__=="__main__":
    app.run(debug=True) # run the flask app 
    