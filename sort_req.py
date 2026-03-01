import pandas as pd

# Load your CSV file
df = pd.read_csv("ride_data.csv")

# Sort by 'ride_count' in descending order
sorted_df = df.sort_values(by='ride_count', ascending=False)

# Show the top N results (optional)
top_rides = sorted_df[['source', 'destination', 'ride_count']].drop_duplicates()

print(top_rides.head(10))  # change 10 to see more