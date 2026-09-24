# Dataset: Hardcoded in-memory transaction data (no Kaggle dataset required)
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

# Build rules from the frequent groups
print("\nAssociation Rules:")

for combo, sup in freq_sets.items():
    if len(combo) < 2:
        continue

    # Split each group into antecedent and consequent
    for size in range(1, len(combo)):
        for lhs in combinations(combo, size):
            rhs = tuple(item for item in combo if item not in lhs)

            lhs_sup = freq_sets[lhs]
            conf = sup / lhs_sup

            # Apply the confidence threshold
            if conf >= min_conf:
                rhs_sup = sum(
                    all(df.loc[idx, item] == 1 for item in rhs)
                    for idx in range(rows)
                ) / rows

                # Calculate the lift of the rule
                lift_val = conf / rhs_sup

                print(
                    lhs, "->", rhs,
                    "| Support:", round(sup, 2),
                    "| Confidence:", round(conf, 2),
                    "| Lift:", round(lift_val, 2)
                )


# --- Summary ---
# This program finds shopping patterns (Association Rules like "Bread -> Milk")
# from small store basket data using Support, Confidence, and Lift.
#
# Important Functions & Concepts:
# - pd.DataFrame()   : Stores whether each customer bought Bread, Milk, or Butter (1/0).
# - combinations()   : Creates all possible product pairs and groups to check.
# - Support          : How often items appear together across all baskets (>= 0.5).
# - Confidence       : How often item B is bought when item A is bought (>= 0.7).
# - Lift             : Checks if items are bought together more than by random chance.