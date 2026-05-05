# from ydata_profiling import ProfileReport
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import seaborn as sns

#colunas
reviews_columns = ['review_id', 'order_id', 'review_score']
order_items_columns = ["order_id", "order_item_id","product_id","seller_id","price","freight_value"]

#read_csv
orders_df = pd.read_csv('src/olist_orders_dataset.csv')
reviews_df = pd.read_csv('src/olist_order_reviews_dataset.csv', usecols=reviews_columns)
items = pd.read_csv("src/olist_order_items_dataset.csv", usecols=order_items_columns)

orders_review_df = orders_df.merge(reviews_df, on="order_id", how="inner")

orders_review_df['order_delivered_customer_date'] = pd.to_datetime(orders_review_df['order_delivered_customer_date'])
orders_review_df['order_estimated_delivery_date'] = pd.to_datetime(orders_review_df['order_estimated_delivery_date'])

orders_review_df['dias_atraso'] = (orders_review_df['order_delivered_customer_date'] - 
                                   orders_review_df['order_estimated_delivery_date']).dt.days

# Criando o Target (1 para Nota Baixa/Ruim, 0 para Nota Alta/Boa)
orders_review_df['is_bad_review'] = np.where(orders_review_df['review_score'] < 4, 1, 0)

df_model = orders_review_df[['order_id', 'dias_atraso', 'is_bad_review']].dropna()

itens_resumo = items.groupby("order_id").agg({
    'price': 'sum',
    'freight_value': 'sum'
}).reset_index()

df_exploracao = df_model.merge(itens_resumo, on='order_id', how='inner')

colunas_corr = ['is_bad_review', 'dias_atraso', 'price', 'freight_value']
matriz_corr = df_exploracao[colunas_corr].corr()

X = df_exploracao[['dias_atraso', 'price', 'freight_value']]
y = df_model['is_bad_review']

scaller = StandardScaler()
X_scaled = scaller.fit_transform(X)


x_train, x_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = LogisticRegression(penalty="l2", class_weight="balanced")
model.fit(x_train, y_train)

# 6. Previsão e Gráfico
y_pred = model.predict(x_test)
acuracia = accuracy_score(y_test, y_pred)

print(f"Acurácia: {acuracia:.2%}")

# Plotando a Matriz de Confusão
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Boa (0)', 'Ruim (1)'])

fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(cmap='RdPu', ax=ax) # RdPu dá um tom profissional/industrial
ax.set_title(f'Matriz de Confusão \nAcurácia Total: {acuracia:.2%}')
plt.show()

# df_vendas = pd.merge(items, products, on='product_id', how='left')
# df_vendas = pd.merge(df_vendas, orders_df, on='order_id', how='left')

# df_tv = df_vendas[df_vendas['product_category_name'].str.contains('eletronicos|informatica|telefonia', na=False)]

# profile = ProfileReport(reviews_df, title="Auditoria de Reviews Olist", explorative=True)
# profile.to_file("auditoria_reviews.html")

plt.figure(figsize=(8, 6))
sns.heatmap(matriz_corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlação: Nota Baixa vs Logística e Preço')
plt.show()