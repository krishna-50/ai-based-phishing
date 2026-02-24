from flask import Flask, render_template, request, jsonify, redirect, url_for
import joblib

app = Flask(__name__)

# Load the trained KNN model
knn_model = joblib.load('model.pkl')  # Use the correct path to your model file

# Load the TF-IDF vectorizer
with open('tfidf_vectorizer.pkl', 'rb') as vectorizer_file:
    tfidf_vectorizer = joblib.load(vectorizer_file)

# Load the label encoder
with open('label_encoder.pkl', 'rb') as label_encoder_file:
    label_encoder = joblib.load(label_encoder_file)

# Function to classify a website
def classify_website(website_name):
    # Create a TF-IDF vector for the input website name
    website_vector = tfidf_vectorizer.transform([website_name])
    
    # Predict the category (0 for phishing, 1 for normal)
    category = knn_model.predict(website_vector)
    
    # Decode the numerical category using the label encoder
    category_label = label_encoder.inverse_transform(category)
    
    # Define categories
    categories = {0: "Bad", 1: "Good"}
    
    # Return the category as "Bad" or "Good"
    return categories[category[0]]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify():
    url = request.form['url']
    result = classify_website(url)
    return jsonify({'category': result, 'url': url})

if __name__ == '__main__':
    app.run(debug=True)
