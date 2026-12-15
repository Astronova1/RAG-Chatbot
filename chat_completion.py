from groq import Groq
from dotenv import load_dotenv
from retriver import top_results , query

load_dotenv()
client = Groq()

def get_chat_completion(top_results, query):

    chat_completion = client.chat.completions.create(

        messages=[
            {
                "role": "system",
                "content": ("You are a financial analyst assistant.\n"
                            "Answer only using the provided context below\n"
                            "Do not use outside knowledge or assume missing numbers.\n"
                            "If the exact answer is not in the context, reply: 'I don't have enough information in the document to answer that.'\n"
                            )
            },
            {
                "role": "user",
                "content": f"Context: \n{top_results}\n\nQuestion: {query}"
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