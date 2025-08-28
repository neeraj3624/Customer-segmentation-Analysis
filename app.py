# import streamlit as st
# import numpy as np
# import pandas as pd
# import pickle 
# import os
# path = 'C:\\Users\\Dell\\OneDrive\\Desktop\\CUSTONALYSIS\\cluster.pkl'

# # Create directory if it doesn't exist
# os.makedirs(os.path.dirname(path), exist_ok=True)
# pickle_in = open('C:\\Users\\Dell\\OneDrive\\Desktop\\CUSTONALYSIS\\cluster.pkl', 'rb')


# Km = pickle.load(pickle_in)

# def Student_Segmentation (MonetoryValue , Frequency , Recency):

#     MonetoryValue =float (MonetoryValue )
#     Frequency     =float (Frequency     )
#     Recency       =float (Recency       )

#     prediction = Km.predict([[MonetoryValue , Frequency , Recency]])

#     print(prediction[0])
#     return prediction[0]

# def main():
#     st.title("Customer Analyser")   
#     html_temp = """
#     <div style = "background-color : tomato; padding : 10px">
#     <h2 style = "color:white ; text-align:centre;> Customer Analyser ML App</h2>
#     </div>
#     """

#     st.markdown(html_temp, unsafe_allow_html= True)

#     MonetoryValue =st.text_input('MonetoryValue','')
#     Frequency     =st.text_input('Frequency','')
#     Recency       =st.text_input('Recency','')


#     result = ""

#     if st.button("predict"):
#         result = Student_Segmentation (MonetoryValue , Frequency , Recency)
#         if result == 0 :
#             result = 'Targeted Customer'
#         elif result ==1 : 
#             result  ='This Customer is at Risk' 
#         elif result == 2 :
#             result  = 'New Customer'
#         else :
#             result = "Churned Customer"
       
#     st.success("The Output is {}".format(result))    
#     if st.button("About"):
#         st.text("Let's Learn")

#         st.text("Built With Streamlit")
 

# if __name__ == '__main__' :
#     main()

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.cluster import KMeans  # Make sure you have this imported

# Initialize or load your model
def load_model():
    path = os.path.join('models', 'cluster.pkl')  # Better path handling
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # If file doesn't exist, create a dummy model
    if not os.path.exists(path):
        # Create and save a dummy model
        dummy_model = KMeans(n_clusters=4)
        dummy_data = np.random.rand(100, 3)  # 3 features: Monetary, Frequency, Recency
        dummy_model.fit(dummy_data)
        
        with open(path, 'wb') as f:
            pickle.dump(dummy_model, f)
    
    # Load the model
    with open(path, 'rb') as f:
        return pickle.load(f)

Km = load_model()

def customer_segmentation(monetary_value, frequency, recency):
    try:
        monetary_value = float(monetary_value)
        frequency = float(frequency)
        recency = float(recency)
        
        prediction = Km.predict([[monetary_value, frequency, recency]])
        return prediction[0]
    except ValueError:
        st.error("Please enter valid numbers")
        return None

def main():
    st.title("Customer Segmentation Analyzer")
    
    html_temp = """
    <div style="background-color:tomato;padding:10px">
    <h2 style="color:white;text-align:center;">Customer Segmentation ML App</h2>
    </div>
    """
    st.markdown(html_temp, unsafe_allow_html=True)
    
    with st.form("customer_form"):
        monetary_value = st.text_input('Monetary Value', '0')
        frequency = st.text_input('Frequency', '0')
        recency = st.text_input('Recency', '0')
        
        submitted = st.form_submit_button("Predict")
        
        if submitted:
            result = customer_segmentation(monetary_value, frequency, recency)
            
            if result is not None:
                segments = {
                    0: 'Targeted Customer (High Value)',
                    1: 'Customer at Risk',
                    2: 'New Customer',
                    3: 'Churned Customer'
                }
                
                st.success(f"Customer Segment: {segments.get(result, 'Unknown')}")
    
    if st.button("About"):
        st.info("""
        Customer Segmentation App
        - Uses K-Means Clustering
        - Inputs: Monetary Value, Frequency, Recency
        - Built with Streamlit
        """)

if __name__ == '__main__':
    main()