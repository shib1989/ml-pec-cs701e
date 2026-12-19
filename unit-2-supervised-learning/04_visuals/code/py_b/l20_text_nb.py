from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

sms = ["free recharge offer", "win free data", "free offer call now",
       "class notes tomorrow", "call me tomorrow", "send class notes"]
label = [1, 1, 1, 0, 0, 0]                    # 1 = spam, 0 = not spam (example SMS)
cv = CountVectorizer()                        # count each word in each SMS
X = cv.fit_transform(sms)
nb = MultinomialNB(alpha=1).fit(X, label)     # alpha = 1: add one to every count
new = cv.transform(["free offer tomorrow"])
print("P(not spam), P(spam) =", nb.predict_proba(new).round(3))
print("answer:", "spam" if nb.predict(new)[0] == 1 else "not spam")
