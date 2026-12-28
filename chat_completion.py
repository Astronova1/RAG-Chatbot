from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    NotFoundError,
    RateLimitError,
)
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError, ServerError
from google.genai import types
import os

load_dotenv()
client = None


class LLMUnavailable(RuntimeError):
    pass


def call_grok(context, query):
    global client

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

    if client is None:
        client = Groq(timeout=30, max_retries=2)

    chat_completion = client.chat.completions.create(

        messages=[
            {
                "role": "system",
                "content": ("You are a financial analyst assistant.\n"
                            "Answer only using the provided context below\n"
                            "Do not use outside knowledge or assume missing numbers.\n"
                            "When a user asks for a financial metric without specifying a date or period, report the values for all comparative periods present in the provided context (e.g., both 2026 and 2025).\n"
                            "If the exact answer is not in the context, reply: 'I don't have enough information in the document to answer that.'\n"
                            )
            },
            {
                "role": "user",
                "content": f"Context: \n{context}\n\nQuestion: {query}"
            }
        ],

        # The language model which will generate the completion.
        model="openai/gpt-oss-120b",

        temperature=0.1,
        max_completion_tokens=512,

        top_p=1,

        stop=None,
    )

    response = chat_completion.choices[0].message.content

    return response

def call_gemini(context, query):
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
    gemini_client = genai.Client()

    generated_content = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Context: \n{context}\n\nQuestion: {query}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a financial analyst assistant.\n"
                "Answer only using the provided context below\n"
                "Do not use outside knowledge or assume missing numbers.\n"
                "When a user asks for a financial metric without specifying a date or period, report the values for all comparative periods present in the provided context (e.g., both 2026 and 2025).\n"
                "If the exact answer is not in the context, reply: 'I don't have enough information in the document to answer that.'\n"
            ),
            temperature=0.1,
            max_output_tokens=512,
            top_p=1.0,
        ),
    )

    return generated_content.text
def get_gemini_chat_completion(top_results, query):
    try:
        response = call_gemini(top_results, query)
    except RuntimeError:
        raise
    except ClientError as e:
        message = e.message.lower()
        if (
            e.code in (401, 403)
            or ("api key" in message and ("invalid" in message or "not valid" in message))
            or "api_key_invalid" in str(e.details).lower()
        ):
            raise RuntimeError("Invalid or unauthorized GEMINI_API_KEY. Check your .env file.") from e
        if e.code == 404:
            raise RuntimeError("Model not found, check the model name") from e
        if e.code == 400:
            raise RuntimeError(f"Invalid request: {e}") from e
        raise LLMUnavailable("Ratelimited even after retries. Try again in a few seconds.") from e
    except ServerError as e:
        raise LLMUnavailable("The AI service is busy right now. Try again shortly.") from e
    except Exception as e: 
        raise LLMUnavailable("The AI service is unreachable right now.") from e

    if not response:
        raise LLMUnavailable("The model returned no content try rephrasing.")
    return response


def get_chat_completion(top_results, query):
    context = "\n\n".join(
        f"Source {chunk_id}:\n{chunk[:2000]}"
        for _, chunk_id, chunk in top_results[: 10]
    )

    try:
        response = call_grok(context, query)
    except RuntimeError:
        raise
    except AuthenticationError as e:
        raise RuntimeError("Invalid GROQ_API_KEY check .env") from e
    except NotFoundError as e:
        raise RuntimeError("Model not found check the model name") from e
    except RateLimitError as e:
        raise LLMUnavailable("Groq is rate limited. Please try again in a minute.") from e
    except (APITimeoutError, APIConnectionError) as e:
        raise LLMUnavailable("Groq could not be reached. Please try again.") from e
    except Exception as e:
        raise LLMUnavailable("The AI service is unavailable. Please try again.") from e

    if not response:
        raise LLMUnavailable("Groq returned an empty response. Please try again.")

    return response