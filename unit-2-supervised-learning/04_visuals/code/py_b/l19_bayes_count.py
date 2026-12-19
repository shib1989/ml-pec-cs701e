from sklearn.datasets import load_iris

df = load_iris(as_frame=True).frame            # 150 real flowers
df["long"] = df["petal length (cm)"] > 5       # what we see: a long petal
virg = df["target"] == 2                       # the class: virginica
prior = virg.mean()                            # P(virginica)
lik = df[virg]["long"].mean()                  # P(long | virginica)
evid = df["long"].mean()                       # P(long)
print("prior", round(prior, 3), " likelihood", round(lik, 3), " evidence", round(evid, 3))
print("Bayes rule :", round(lik * prior / evid, 3))
print("by counting:", round(virg[df["long"]].mean(), 3))
