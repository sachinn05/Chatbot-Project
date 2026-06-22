"""
Intelligent Customer Support Chatbot
-------------------------------------
Maps directly onto the 5 steps of the assignment:

  Step 1 - Define intents & collect data      -> intents.json
  Step 2 - Preprocess text & "train" a model   -> clean_text() + build_intent_embeddings()
  Step 3 - Transformer-based language models   -> SentenceTransformer (understanding)
                                                   + DialoGPT (generating fallback replies)
  Step 4 - Context handling & fallback logic   -> SupportChatbot.history / last_intent / get_response()
  Step 5 - Evaluate & improve accuracy         -> see evaluate.py

This uses PRE-TRAINED models only (no training from scratch needed), so it
runs on a normal laptop CPU - no GPU required.
"""

import json
import re
import random

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


# ----------------------------------------------------------------------
# STEP 2: Text preprocessing
# ----------------------------------------------------------------------
def clean_text(text):
    """Lowercase, trim, and strip punctuation noise before the model sees it."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s']", "", text)   # keep letters, numbers, spaces, apostrophes
    text = re.sub(r"\s+", " ", text)
    return text


class SupportChatbot:
    def __init__(self, intents_path="intents.json", confidence_threshold=0.55):
        self.confidence_threshold = confidence_threshold
        self.intents = self._load_intents(intents_path)

        # --- STEP 3a: pre-trained transformer for understanding text ---
        print("Loading sentence embedding model (first run downloads ~80MB)...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        # --- STEP 2: build a lightweight "intent classifier" on top of the
        # pre-trained embeddings - no training loop needed, just encode
        # every example phrase once and compare against it later ---
        self.pattern_texts, self.pattern_tags = self._flatten_patterns()
        self.pattern_embeddings = self.embedder.encode(
            self.pattern_texts, convert_to_numpy=True
        )

        # --- STEP 3b: generative transformer model, loaded only if/when needed ---
        self._gen_model = None
        self._gen_tokenizer = None
        self._chat_history_ids = None

        # --- STEP 4: conversation context ---
        self.history = []        # list of (user_msg, bot_msg) tuples
        self.last_intent = None

    # ------------------------------------------------------------------
    def _load_intents(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["intents"]

    def _flatten_patterns(self):
        """Turn intents.json into two parallel lists: example phrase -> tag."""
        texts, tags = [], []
        for intent in self.intents:
            for pattern in intent["patterns"]:
                texts.append(clean_text(pattern))
                tags.append(intent["tag"])
        return texts, tags

    @staticmethod
    def _cosine_similarity(a, b):
        a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
        b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
        return np.dot(a_norm, b_norm.T)

    # ------------------------------------------------------------------
    # STEP 3a: figure out what the user means
    # ------------------------------------------------------------------
    def predict_intent(self, user_text):
        cleaned = clean_text(user_text)
        query_embedding = self.embedder.encode([cleaned], convert_to_numpy=True)
        similarities = self._cosine_similarity(query_embedding, self.pattern_embeddings)[0]
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])
        best_tag = self.pattern_tags[best_idx]
        return best_tag, best_score

    def _get_intent_response(self, tag):
        for intent in self.intents:
            if intent["tag"] == tag:
                return random.choice(intent["responses"])
        return None

    # ------------------------------------------------------------------
    # STEP 3b: generate a free-form reply when nothing matches well
    # ------------------------------------------------------------------
    def _load_generative_model(self):
        if self._gen_model is None:
            print("Loading fallback conversation model (first run downloads ~350MB)...")
            self._gen_tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
            self._gen_model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")

    def _generate_fallback(self, user_text):
        self._load_generative_model()
        new_input_ids = self._gen_tokenizer.encode(
            user_text + self._gen_tokenizer.eos_token, return_tensors="pt"
        )
        bot_input_ids = (
            torch.cat([self._chat_history_ids, new_input_ids], dim=-1)
            if self._chat_history_ids is not None
            else new_input_ids
        )
        output_ids = self._gen_model.generate(
            bot_input_ids,
            max_length=bot_input_ids.shape[-1] + 60,
            pad_token_id=self._gen_tokenizer.eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.9,
            temperature=0.7,
        )
        self._chat_history_ids = output_ids
        reply = self._gen_tokenizer.decode(
            output_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True
        ).strip()
        return reply or "Could you tell me a bit more about what you need help with?"

    # ------------------------------------------------------------------
    # STEP 4: combine everything + handle context/fallback
    # ------------------------------------------------------------------
    def get_response(self, user_text):
        tag, score = self.predict_intent(user_text)

        if score >= self.confidence_threshold:
            response = self._get_intent_response(tag)
            self.last_intent = tag
        elif self.last_intent and len(user_text.split()) <= 4:
            # Short, low-confidence reply right after a known topic -
            # treat it as a continuation (e.g. user just typed an order ID).
            topic = self.last_intent.replace("_", " ")
            response = f"Got it, I've noted that for your {topic} request. Anything else I can help with?"
            tag = self.last_intent
        else:
            response = self._generate_fallback(user_text)
            tag = "fallback"

        self.history.append((user_text, response))
        if len(self.history) > 5:
            self.history.pop(0)

        return response, tag, score


def chat_loop():
    bot = SupportChatbot()
    print("\nSupport Bot is ready! Type 'quit' to exit.\n")
    while True:
        user_text = input("You: ")
        if user_text.lower().strip() in ("quit", "exit", "bye"):
            print("Bot: Thanks for chatting with us. Goodbye!")
            break
        response, tag, score = bot.get_response(user_text)
        print(f"Bot: {response}")
        # Uncomment the next line while developing, to see what the model detected:
        # print(f"   [debug] intent={tag}, confidence={score:.2f}")


if __name__ == "__main__":
    chat_loop()
