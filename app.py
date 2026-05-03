import ttkbootstrap as tb
from ttkbootstrap.constants import *
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("spam.csv")
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# ML model
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(data['message'])
y = data['label']

model = MultinomialNB()
model.fit(X, y)

# UI Window (Modern Theme)
app = tb.Window(themename="darkly")
app.title("Email Spam Detection System")
app.geometry("600x400")

# Title
title = tb.Label(app, text="📧 Spam Detection System", font=("Helvetica", 20, "bold"))
title.pack(pady=20)

# Input box
msg_entry = tb.Text(app, height=6, width=60)
msg_entry.pack(pady=10)

# Result label
result_label = tb.Label(app, text="", font=("Helvetica", 14))
result_label.pack(pady=10)

# Prediction function
def check_spam():
    msg = msg_entry.get("1.0", "end").strip()

    if msg == "":
        result_label.config(text="Please enter a message", bootstyle="warning")
        return

    msg_vec = vectorizer.transform([msg])
    pred = model.predict(msg_vec)

    if pred[0] == 1:
        result_label.config(text="🚨 SPAM EMAIL DETECTED", bootstyle="danger")
    else:
        result_label.config(text="✅ NOT SPAM", bootstyle="success")

# Button
btn = tb.Button(app, text="Check Message", bootstyle="primary", command=check_spam)
btn.pack(pady=10)

# Run app
app.mainloop()