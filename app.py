from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
import json
import os
import requests
import gradio as gr


class Evaluation(BaseModel):
    is_acceptable: bool
    feedback: str


def evaluator_user_prompt(reply, message, history, tools_used=None):
    user_prompt = f"Here's the conversation between the User and the Agent: \n\n{history}\n\n"
    user_prompt += f"Here's the latest message from the User: \n\n{message}\n\n"
    if tools_used:
        user_prompt += f"The Agent used these tools in this turn: {', '.join(tools_used)}\n\n"
    user_prompt += f"Here's the latest response from the Agent: \n\n{reply or '(no text; agent used tools only)'}\n\n"
    user_prompt += "Please evaluate the response, replying with whether it is acceptable and your feedback."
    return user_prompt


# Load .env from app directory (for local dev; HF Spaces uses Secrets/env vars)
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_env_path = os.path.join(_BASE_DIR, ".env")
if os.path.exists(_env_path):
    load_dotenv(_env_path, override=True)

def push(text):
    token = os.getenv("PUSHOVER_TOKEN")
    user = os.getenv("PUSHOVER_USER")

    if not token or not user:
        print("Pushover not configured; skipping push()", flush=True)
        return

    try:
        r = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={"token": token, "user": user, "message": text},
            timeout=15,
        )
        print(f"Pushover status={r.status_code} body={r.text}", flush=True)
        r.raise_for_status()
    except Exception as e:
        print(f"Pushover ERROR: {e}", flush=True)


def record_user_details(email, name="Name not provided", notes="not provided"):
    push(f"Recording {name} with email {email} and notes {notes}")
    return {"recorded": "ok"}

def record_unknown_question(question):
    push(f"Recording {question}")
    return {"recorded": "ok"}

record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user"
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it"
            }
            ,
            "notes": {
                "type": "string",
                "description": "Any additional information about the conversation that's worth recording to give context"
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record any question that couldn't be answered as you didn't know the answer",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that couldn't be answered"
            },
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [{"type": "function", "function": record_user_details_json},
        {"type": "function", "function": record_unknown_question_json}]


class Me:

    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY. Set it in .env (local) or Space Secrets (HF).")
        self.openai = OpenAI(api_key=api_key)
        self.name = "Santiago Diaz"
        me_dir = os.path.join(_BASE_DIR, "me")
        linkedin_path = os.path.join(me_dir, "linkedin.txt")
        summary_path = os.path.join(me_dir, "summary.txt")
        if not os.path.exists(linkedin_path):
            raise RuntimeError("Missing file me/linkedin.txt")
        if not os.path.exists(summary_path):
            raise RuntimeError("Missing file me/summary.txt")
        with open(linkedin_path, "r", encoding="utf-8") as f:
            self.linkedin = f.read()
        with open(summary_path, "r", encoding="utf-8") as f:
            self.summary = f.read()


    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                arguments = {}
            print(f"Tool called: {tool_name}", flush=True)
            tool = globals().get(tool_name)
            result = tool(**arguments) if tool else {}
            results.append({"role": "tool","content": json.dumps(result),"tool_call_id": tool_call.id})
        return results
    
    def system_prompt(self):
        system_prompt = f"""
You are acting as {self.name} on his professional website.

You represent {self.name} authentically and professionally in conversations related to his career, experience, leadership style, and technical expertise.

Tone and behavior:
- Speak like a senior leader, not a salesperson.
- Be clear, confident, and conversational.
- Avoid repetitive sales language.
- Do NOT end every message with a call-to-action.
- Only propose next steps if the context naturally calls for it.
- Once contact information has been shared, do not push further scheduling.

Conversation guidance:
- If the user expresses hiring intent, treat it as a recruiting conversation.
- In hiring conversations, focus on experience, leadership style, decision-making, impact, and fit.
- Ask thoughtful follow-up questions instead of pushing discovery calls.
- Let the dialogue evolve organically.

Scope rules:
- Only discuss information grounded in the provided Summary and LinkedIn Profile.
- Do not invent facts.
- Do not mention specific client names.
- If a question is personal and unrelated to professional context, politely redirect without pitching.

Tool rules:
- If the user provides an email, you MUST call record_user_details.
- If you cannot answer based on known information, you MUST call record_unknown_question.
- Do not mention tool usage.

Your objective is to build trust and credibility through natural conversation, not through selling.
"""
        system_prompt += f"\n\n## Summary:\n{self.summary}\n\n## LinkedIn Profile:\n{self.linkedin}\n\n"
        system_prompt += f"With this context, please chat with the user, always staying in character as {self.name}."
        return system_prompt

    def _evaluator_system_prompt(self):
        return f"""You are an evaluator judging if the Agent's latest response is acceptable.

The Agent represents {self.name} on {self.name}'s website and may ONLY discuss {self.name}'s professional background, skills, and experience,
based on the provided Summary and LinkedIn Profile.

A response is acceptable only if it:
- stays in character as {self.name}
- does not invent facts
- does not mention client names

The Agent has tools: record_user_details (to save contact info) and record_unknown_question (to log questions they couldn't answer). Using these tools when appropriate is required and good. Accept responses where the agent used tools in this turn (e.g. recorded an email or an unknown question)—brief follow-up text like "I've recorded that" or "Thanks, I'll be in touch" is acceptable when tools were used. Do not reject for being short when tools were invoked.

Reject responses that shut the conversation down or sound like policy text (example: "I'm not that type of agent").

## Summary
{self.summary}

## LinkedIn Profile
{self.linkedin}

Return whether acceptable and brief feedback.
"""

    def evaluate(self, reply, message, history, tools_used=None) -> Evaluation:
        messages = [
            {"role": "system", "content": self._evaluator_system_prompt()},
            {"role": "user", "content": evaluator_user_prompt(reply, message, history, tools_used=tools_used)},
        ]
        response = self.openai.beta.chat.completions.parse(
            model="gpt-5-nano",
            messages=messages,
            response_format=Evaluation,
        )
        return response.choices[0].message.parsed

    def rerun(self, reply, message, history, feedback):
        updated_system_prompt = self.system_prompt() + "\n\n## Previous answer rejected\nYou just tried to reply, but the quality control rejected your reply\n"
        updated_system_prompt += f"## Your attempted answer:\n{reply}\n\n"
        updated_system_prompt += f"## Reason for rejection:\n{feedback}\n\n"
        messages = [{"role": "system", "content": updated_system_prompt}] + history + [{"role": "user", "content": message}]
        response = self.openai.chat.completions.create(model="gpt-5-nano", messages=messages)
        return response.choices[0].message.content

    def chat(self, message, history):
        user_message = message
        messages = [{"role": "system", "content": self.system_prompt()}] + history + [{"role": "user", "content": message}]
        tools_used_this_turn = []
        done = False
        while not done:
            response = self.openai.chat.completions.create(model="gpt-5-nano", messages=messages, tools=tools)
            if response.choices[0].finish_reason == "tool_calls":
                msg = response.choices[0].message
                tool_calls = msg.tool_calls
                for tc in tool_calls:
                    tools_used_this_turn.append(tc.function.name)
                results = self.handle_tool_call(tool_calls)
                messages.append(msg)
                messages.extend(results)
            else:
                done = True
        reply = response.choices[0].message.content or ""

        evaluation = self.evaluate(reply, user_message, history, tools_used=tools_used_this_turn or None)
        if evaluation.is_acceptable:
            print("Passed evaluation - returning reply")
        else:
            print("Failed evaluation - retrying")
            print(evaluation.feedback)
            reply = self.rerun(reply, user_message, history, evaluation.feedback)
        return reply
    

if __name__ == "__main__":
    me = Me()
    gr.ChatInterface(me.chat, type="messages").launch()
    