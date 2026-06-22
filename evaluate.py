"""
Step 5: Evaluate the chatbot's accuracy and find weak spots.

These test queries are phrased DIFFERENTLY from the patterns in intents.json
on purpose - that's the only way to tell whether the bot generalizes, rather
than just memorizing exact phrases.
"""

from chatbot import SupportChatbot
from sklearn.metrics import accuracy_score, classification_report

test_cases = [
    ("hey there, how are you", "greeting"),
    ("can you tell me where my package is", "order_status"),
    ("I'd like to send this item back", "return_policy"),
    ("please refund me asap", "refund_request"),
    ("how much does delivery cost", "shipping_info"),
    ("my card got charged twice for one order", "payment_issue"),
    ("the product I got is broken", "complaint"),
    ("can I speak with someone real", "talk_to_human"),
    ("thanks so much for your help", "thanks"),
    ("see ya", "goodbye"),
]


def run_evaluation():
    bot = SupportChatbot()
    y_true, y_pred = [], []

    print(f"{'Query':42} {'Expected':16} {'Predicted':16} {'Score':6}")
    print("-" * 84)
    for query, expected in test_cases:
        predicted, score = bot.predict_intent(query)
        y_true.append(expected)
        y_pred.append(predicted)
        print(f"{query:42} {expected:16} {predicted:16} {score:.2f}")

    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall accuracy: {acc * 100:.1f}%\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    print(
        "Tip: for any row that's wrong, add the test phrase (or something\n"
        "similar to it) into that intent's 'patterns' list in intents.json,\n"
        "then re-run this script to confirm the fix worked."
    )


if __name__ == "__main__":
    run_evaluation()
