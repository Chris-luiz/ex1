import pandas as pd
# from ydata_profiling import ProfileReport

items = pd.read_csv('src/olist_order_items_dataset.csv')
products = pd.read_csv('src/olist_products_dataset.csv')

orders_df = pd.read_csv('src/olist_orders_dataset.csv')
reviews_df = pd.read_csv('src/olist_order_reviews_dataset.csv')

orders_review_df = orders_df.merge(reviews_df, on="order_id", how="inner" )
print(orders_review_df[orders_review_df['review_score'] < 4].head())

# df_vendas = pd.merge(items, products, on='product_id', how='left')
# df_vendas = pd.merge(df_vendas, orders_df, on='order_id', how='left')

# df_tv = df_vendas[df_vendas['product_category_name'].str.contains('eletronicos|informatica|telefonia', na=False)]

# profile = ProfileReport(items, title="Auditoria de Vendas Olist - Foco Indústria", explorative=True)
# profile.to_file("auditoria_olist.html")

# print(df_tv.describe())