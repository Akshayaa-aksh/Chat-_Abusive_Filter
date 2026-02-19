import pandas as pd
import random

normal_messages = [
    "Hello, how are you?",
    "Let's catch up tomorrow",
    "Good morning!",
    "See you soon",
    "That sounds great",
    "Happy birthday!",
    "Congratulations on your success",
    "Nice to meet you",
    "Hope you're doing well",
    "Thank you so much"
]

abusive_messages = [
    "You are stupid",
    "Shut up idiot",
    "You are useless",
    "Get lost loser",
    "You are so dumb",
    "I hate you",
    "You're such a fool",
    "Pathetic person",
    "You are disgusting",
    "Moron"
]

data = []

for _ in range(100):
    data.append([random.choice(normal_messages), "normal"])

for _ in range(100):
    data.append([random.choice(abusive_messages), "abusive"])

df = pd.DataFrame(data, columns=["text", "label"])
df.to_csv("chat_dataset.csv", index=False)

print("Dataset created successfully!")
