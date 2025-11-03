import os, json
from collections import Counter

base = r"dataset/PlantVillage"   # 👈 Change if your dataset path is different

classes = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))])
counts = {c: len(os.listdir(os.path.join(base, c))) for c in classes}
print("Num classes:", len(classes))
print("Counts per class (sample):")
for k in sorted(counts, key=counts.get)[:10]:
    print(k, counts[k])
print("Total images:", sum(counts.values()))

with open("class_counts.json", "w") as f:
    json.dump(counts, f, indent=2)
