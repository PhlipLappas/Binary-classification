from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

x = [
    "This movie was amazing and I loved every minute of it.",
    "Fantastic film, the actors were incredible.",
    "I enjoyed this movie a lot, it was beautiful.",
    "Absolutely wonderful experience, highly recommended.",
    "Great story and excellent acting.",
    "One of the best movies I have seen this year.",
    "The soundtrack was fantastic and emotional.",
    "Brilliant plot, executed perfectly.",
    "I would definitely watch this again.",
    "A masterpiece, truly impressive.",
    "Such a heartwarming movie, I smiled the whole time.",
    "Very entertaining and well written.",
    "I was amazed by how good this film was.",
    "Excellent pacing and great character development.",
    "Loved it! A truly great movie.",
    "Underwhelming and forgettable film.",
    "This movie was terrible and I hated it.",
    "Awful film, the acting was horrible.",
    "I regret watching this movie, total waste of time.",
    "Boring and predictable storyline.",
    "One of the worst movies I have ever seen.",
    "Bad editing, bad acting, bad everything.",
    'The film made NO_SENSE and was poorly directed.',
    "Terrible experience, I almost fell asleep.",
    "I disliked the movie from start to finish.",
    "Horrible script and terrible performances.",
    "The movie was disappointing and dull.",
    "Absolutely awful, I want my time back.",
    "Poorly executed idea with terrible writing.",
    "This film was a complete disaster.",
    "Not_worth watching at all.",
    "The movie was boring and slow.",
    "If I could go back in time I would have never come to watch this movie.",
    "the protagonist was acting_poorly, a bad movie for me."
]

y = [
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
]

custom_stopwords = list(ENGLISH_STOP_WORDS - {"no", "not", "never"})

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words=custom_stopwords
)

x_vectors = vectorizer.fit_transform(x)

X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
    x_vectors, y, x,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

print("\nWrong predictions:\n")
for text, true, pred in zip(text_test, y_test, y_pred):
    if true != pred:
        print(f"Text: {text}")
        print(f"True label: {true}, Predicted: {pred}")
        print("-" * 40)

test_sentence = "this movie is awful"
vector = vectorizer.transform([test_sentence])
prediction = model.predict(vector)[0]

print("\nPrediction for test sentence:")
print("Negative" if prediction == 0 else "Positive")



