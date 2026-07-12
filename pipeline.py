from train_models import train_all
from evaluate_models import evaluate
from select_best_models import select_best

print("1/3 Training 32 experiments...")
train_all()
print("2/3 Ranking model results...")
evaluate()
print("3/3 Selecting best network and endpoint models...")
print(select_best())
print("Pipeline completed.")
