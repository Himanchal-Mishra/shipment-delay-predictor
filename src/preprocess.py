import pandas as pd

def preprocess(df):
    df['Weight_bucket'] = pd.cut(df['Weight_in_gms'],
                                  bins=[0, 2000, 4000, 8000],
                                  labels=[0, 1, 2],
                                  include_lowest=True).astype(int)
    df['High_discount'] = (df['Discount_offered'] > 40).astype(int)
    df['Cost_per_gram'] = (df['Cost_of_the_Product'] / df['Weight_in_gms']).round(4)
    df['Engagement_score'] = df['Prior_purchases'] + df['Customer_rating']
    return df