import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from lc-course!")

    information = """
    Amateru is a Commander of the Tenrou nation, one of the highest ranks of Tenrou nation, Commander of the Eastern Army. She is a member of the Ten Stars of Tenrou.
    She's shown to have a strong sense of loyalty to her king, country and comrades, and at first is shown to be a kind and sensitive woman seeing as how she comforted her fellow general Yomihime about her defeat and failure to capture Soukai, and loss of her underling, Kyoukotsu, while Mizuchi berates Yomihime and even shed tears at his death and lamented the loss of his potential he could have brought to their country,she also displayed a vengeful side seeing as how she immediately wanted to plan how to avenge his death with Yomihime. Like the rest of her comrades and country men she's displayed a rather violent and nonchalant disregard for life, seeing as how she casually explained/showed how she severed two severed heads into two halves then knitted them together, before casually showing off  her handywork.
    """

    summary_template = """
    given the information {information} about a person I want you to create:
        1. short summary
        2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    #llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    llm = ChatOllama(model="gemma4:12b", temperature=0.1)
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
