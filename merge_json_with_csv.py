import json
import pandas as pd

# Load existing CSVs
df_train = pd.read_csv("train_data_chatbot.csv")
df_val = pd.read_csv("validation_data_chatbot.csv")

# Combine them
df_all = pd.concat([df_train, df_val], ignore_index=True)

# Load the JSON intents
with open("mental_health_data.json", "r") as f:
    intents = json.load(f)

# Convert JSON intents to rows
json_rows = []
for intent in intents["intents"]:
    tag = intent["tag"]
    for pattern in intent["patterns"]:
        for response in intent["responses"]:
            json_rows.append({
                "short_question": pattern,
                "short_answer": response
            })

df_json = pd.DataFrame(json_rows)

# Merge all data together
final_df = pd.concat([df_all, df_json], ignore_index=True)
final_df.drop_duplicates(subset=["short_question"], inplace=True)

# Save new training data
final_df.to_csv("merged_training_data.csv", index=False)

print("Merged data saved as merged_training_data.csv")
