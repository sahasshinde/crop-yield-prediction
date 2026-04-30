import pandas as pd
import streamlit as st
import joblib


# Load model and encoders
rf = joblib.load('crop_yield_model.pkl')
le_crop = joblib.load('le_crop.pkl')
le_state = joblib.load('le_state.pkl')

st.title('🌾 Crop Yield Prediction India')
st.write('Predict crop yield based on cultivation cost and location')

# Input fields
crop = st.selectbox('Select Crop', le_crop.classes_)
state = st.selectbox('Select State', le_state.classes_)
cost_a2fl = st.number_input('Cost of Cultivation A2+FL (₹/Hectare)', min_value=0.0)
cost_c2 = st.number_input('Cost of Cultivation C2 (₹/Hectare)', min_value=0.0)
cost_quintal = st.number_input('Cost of Production per Quintal (₹)', min_value=0.0)

if st.button('Predict Yield'):
    crop_encoded = le_crop.transform([crop])[0]
    state_encoded = le_state.transform([state])[0]
    
    features = pd.DataFrame([[crop_encoded, state_encoded, cost_a2fl, cost_c2, cost_quintal]], 
                        columns=['Crop_encoded', 'State_encoded', 'Cost_A2FL', 'Cost_C2', 'Cost_Per_Quintal'])
    prediction = rf.predict(features)[0]
    
    st.success(f'Predicted Yield: {prediction:.2f} Quintals/Hectare')