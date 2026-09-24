import pandas as pd
from itertools import combinations

# Store shopping records for each product
data = {
    'Bread':  [1, 1, 1, 0, 1, 0],
    'Milk':   [1, 1, 0, 1, 1, 1],
    'Butter': [0, 1, 1, 1, 1, 0]
}

df = pd.DataFrame(data)

# Set the minimum support and confidence values
min_sup = 0.5
min_conf = 0.7
rows = len(df)
cols = list(df.columns)
freq_sets = {}

# Check all possible product combinations
for size in range(1, len(cols) + 1):
    for combo in combinations(cols, size):
        matches = sum(
            all(df.loc[idx, item] == 1 for item in combo)
            for idx in range(rows)
        )

        sup = matches / rows

        # Keep combinations that meet the support limit
        if sup >= min_sup:
            freq_sets[combo] = sup

# Show the frequent product groups
print("Frequent Itemsets:")
for combo, sup in freq_sets.items():
    print(combo, "Support:", round(sup, 2))
