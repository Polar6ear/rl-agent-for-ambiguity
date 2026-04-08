import os
import json
from openai import OpenAI
from env.environment import RLAgentEnv, Action
from env.tasks import TASKS

# ──────────────────────────────────────────────
# Environment Variables
# ──────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "gpt-4.1-mini")
HF_TOKEN     = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

# ──────────────────────────────────────────────
# LLM-based Action Decider
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are an AI command router. Your job is to read a user's natural language command and decide which single action to take RIGHT NOW.

Available actions:
- send_whatsapp     → User wants to send a WhatsApp/text message
- send_email        → User wants to send an email
- order_product     → User wants to order/buy something online
- search_web        → User wants to search for information
- ask_clarification → Critical info is missing (e.g. platform not specified for an order)

Decision Rules (apply IN ORDER):
1. Check action_history first:
   - If "ask_clarification" is already in action_history AND the command is about ordering → return "order_product" immediately. Do NOT ask again.
2. If the command is about ordering AND context platform is null/missing AND history is empty → return "ask_clarification"
3. If context has enough info → pick the most specific action directly.

CRITICAL: Never repeat an action that is already in action_history. If clarification was already asked, move forward.

Return ONLY a raw JSON object. No markdown, no explanation.
Example: {"action": "order_product", "reason": "clarification already done"}
"""

def decide_action_llm(user_input: str, context: dict, history: list) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"User command: {user_input}\n"
                f"Context: {json.dumps(context)}\n"
                f"action_history (already done): {json.dumps(history)}\n"
                f"Has clarification been asked already? {'YES - do NOT ask again, proceed to the final action' if 'ask_clarification' in history else 'NO'}\n"
                f"What single action should be taken RIGHT NOW?"
            )
        }
    ]

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=100,
            temperature=0.0
        )
        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)
        return parsed.get("action", "ask_clarification")
    except Exception as e:
        return "ask_clarification"  # safe fallback

# ──────────────────────────────────────────────
# Main Inference Loop
# ──────────────────────────────────────────────
if __name__ == "__main__":
    for task in TASKS:
        env   = RLAgentEnv(task)
        obs   = env.reset()
        done  = False
        step  = 0
        rewards = []

        print(f"[START] task={task['name']} env=command-agent model={MODEL_NAME}")

        while not done:
            step += 1

            # LLM decides the action
            action_str = decide_action_llm(
                obs.user_input,
                obs.context,
                obs.history
            )

            action = Action(action_type=action_str)
            obs, reward, done, info = env.step(action)

            rewards.append(f"{reward:.2f}")
            print(
                f"[STEP] step={step} action={action_str} "
                f"reward={reward:.2f} done={str(done).lower()} error=null"
            )

        env.close()
        print(
            f"[END] success={str(done).lower()} "
            f"steps={step} rewards={','.join(rewards)}\n"
        )