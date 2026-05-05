# ===== FUSION MODEL =====

# outputs from your models (you can update these)
ecg_output = 0.94
xray_output = 0.72
ehr_output = 0.85

# ===== METHOD 1: SIMPLE AVERAGE =====
final_score = (ecg_output + xray_output + ehr_output) / 3

print("Fusion Score:", final_score)

# ===== FINAL DECISION =====
if final_score > 0.5:
    print("🩺 Disease Detected")
else:
    print("✅ Normal")