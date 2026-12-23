
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

descriptions = [
    "ifood pedido restaurante",
    "restaurante central",
    "padaria compra pão",
    "lanchonete hambúrguer",
    "uber corrida",
    "posto combustível gasolina",
    "99 corrida motorista",
    "abastecimento veículo",
    "netflix assinatura",
    "cinema ingresso",
    "spotify assinatura",
    "show ingresso musical"
]

categories = [
    "alimentacao",
    "alimentacao",
    "alimentacao",
    "alimentacao",
    "transporte",
    "transporte",
    "transporte",
    "transporte",
    "entretenimento",
    "entretenimento",
    "entretenimento",
    "entretenimento"
]

model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

model.fit(descriptions)

transaction = "Restaurante Italiano"

prediction = model.predict([transaction])[0]
probabilities = model.predict_log_proba([transaction])[0]

print("Categoria:", prediction)

for category, probability in zip(
    model.classes_, probabilities
):
    print(category, round(probability, 3))